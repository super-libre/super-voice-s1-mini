# Notes on the Burn port

The measurements and findings behind choices in the code. The code's comments
say what it does and why; the numbers, and how they were found, are here.

Measured on 2026-10-20 on an RTX 3090 (NVIDIA driver 610.57) and a Ryzen 9
5900X, a desktop that was running other work at the time: a Voxtral backend
held 9 GB of the card and a Qwen TTS backend 2.4 GB, and other builds came
and went on the CPU. Timings vary between runs for it, by up to about 30% on
the CPU, and a first load's kernel build took up to twice as long on a busy
CPU as on a quieter one. The candle build compared against is this
repository's previous commit, `3d37855`, built for CUDA with
`CUDA_COMPUTE_CAP=86` and for the CPU.

## The weights

The backend downloads the Q4_K_M GGUF. A GPU build keeps its Q4_K and Q6_K
blocks and computes with them (`burn-kquant`, in the Burn fork, through
`src/qwen3/kquant.rs`; below); the CPU build dequantizes them as it loads
(`src/gguf.rs`), into f32.

- **Bit for bit.** A throwaway program linking candle-core at the revision
  the candle backend pinned dequantized every tensor of the shipped file with
  both: all 311 tensors, 751,632,384 values, came out bit-identical.
- **The output head is its own tensor.** The GGUF stores `output.weight` in
  Q6_K beside a Q4_K `token_embd.weight`, a materialized copy of the tied
  embedding, quantized differently. candle used it as the head, and so does
  this port, which is 311 MB of the 1.5 GB of f16 weights.
- **Time.** Reading and dequantizing the file takes 0.9–1.1 s on CUDA and
  Vulkan and 1.3 s on flex, and 2.6–2.8 s in a CUDA load into an empty
  kernel cache.
- **Download.** The BF16 safetensors in the model's own repository are 1.5 GB
  and would load through burn-store unchanged. The Q4_K_M is 484 MB, it is
  the build the published accuracy was measured on, and it is what installed
  backends already have; dequantizing it costs a second of the load.

## Blocks on the GPU

Measured on 2026-12-12 on the AMD BC-250 below, with the Vulkan build (RADV),
over 1,000 rows of a held-out dictation set and against the same build
dequantizing into f16.

Every matrix of the file stays in its blocks: 168 Q4_K, the other 29
(`output.weight` and half of `attn_v` and `ffn_down`) Q6_K. They load into
u32 words, repacked so a block starts on a word: 38 words to a Q4_K block of
256 values, 53 to a Q6_K one. Three kernels read them:

- **A decode step** multiplies the one row of activations by the blocks
  directly, sixteen output rows to a cube of 256 units, two to each 32.
- **A prefill** unpacks each matrix into a temporary f16 copy and multiplies
  by that, the same matmul it runs on dense weights; one matrix is unpacked
  at a time.
- **The embedding** unpacks only the rows of the prompt's tokens.

`S1_MINI_WEIGHTS=dense` in the environment loads the dequantized f16 weights
instead, on any GPU, to compare against them.

The table below is from the build the blocks came in with (2026-12-12),
before the decode step was captured and pipelined, the norms fused and the
memory cleaned up after the warm-up. Its comparison of blocks against dense
weights still stands; its absolute numbers do not.

| 2026-12-12 build | f16, dequantized | blocks |
|---|---:|---:|
| GPU memory, idle | 2.06 GiB | 1.12 GiB |
| GPU memory, peak during requests | 2.08 GiB | 1.14 GiB |
| GPU memory, peak of a first load | 3.87 GiB | 3.00 GiB |
| decode, a token | 23.3 ms | 20.6 ms |
| prefill, 40 tokens | 96 ms | 98 ms |
| prefill, 100 tokens | 102 ms | 99 ms |

The build of 2026-12-15 (the decode step and the memory are below; a first load
now takes less). Memory is the process's, after a load with a warm kernel cache;
the times are `model::tests::prefill_and_decode_times`, two runs each.

| 2026-12-15 build | f16, dequantized | blocks |
|---|---:|---:|
| GPU memory, idle | 1.71 GiB | 0.78 GiB |
| GPU memory, peak during requests | 1.94 GiB | 1.01 GiB |
| GPU memory, peak of a first load | 3.87 GiB | 2.94 GiB |
| decode, a token, at 40 positions | 4.33–4.34 ms | 2.92–2.93 ms |
| decode, a token, at 400 positions | 4.44 ms | 3.02 ms |
| prefill, 40 tokens | 43 ms | 45–46 ms |
| prefill, 400 tokens | 175–176 ms | 183 ms |

- **Output.** In the 2026-12-12 build, 979 of 1,000 outputs were identical
  to the dequantized build's, and the share that matched the reference
  exactly was the same: 15.2% against 15.1%, and both repeated their own
  outputs exactly from run to run. In the current one, 198 of the first 200
  were, and 30 of each matched the reference exactly.
- **Agreement.** The kernels unpack exactly what `src/gguf.rs` dequantizes,
  and the decode step matches a dense matmul over the same values to 1e-3
  (`burn-kquant`'s tests, and `kquant::tests` for `src/gguf.rs`); the whole
  model's logits agree to 1e-4 of their range
  (`model::tests`).

## The decode step

Measured on 2026-12-15 on the BC-250, Vulkan, over the first 200 rows of the
held-out dictation set, after the load's warm-up.

- **One dispatch a token.** A decode step is captured once per attention
  window (256, 512, 1024 and 2048 positions) and replayed: the 28 layers'
  kernels go to the GPU as one submission. Every captured step reads its
  token and position from one shared input tensor (`StepState.inputs`).
  Before each replay the host builds that step's own small input tensor, the
  token and the position, and copies it into the shared one in place; the
  step itself writes no input. Its keys and values are then stored in place
  at the position read from that per-step tensor, not from the shared one,
  which the next step's inputs overwrite.
- **Replay safety.** This holds only with the CubeCL fork's wgpu
  replay-memory fix: a replay is handed none of the memory the pool gave out
  since its capture, so the per-step tensors written between replays keep
  their values through them. Without it a replay may write over memory
  handed out after its capture, such as a per-step tensor, and the decode
  goes wrong with no error.
- **Pipelined.** The next step is queued before the last one's token is read
  back, so the GPU never waits for the CPU between tokens.
- **Fused norms.** The hidden norms run as one kernel
  (`burn_kquant::rms_norm`), and each head's query and key norms run with
  their rotation in one more (`burn_kquant::norm_rope`). The plain
  `RmsNorm::forward` took 3.3 ms a token where the fused one takes 3.0, and a
  separate norm and rotation 3.9 ms.

| | this build | before the synced stack |
|---|---:|---:|
| decode, a token | 3.0 ms | 3.1–3.5 ms |
| prefill, 128 positions | 62 ms | 69 ms |
| prefill, 512 positions | 188 ms | 224 ms |
| 200 requests, total | 53.4 s | 57.7 s |
| request, median | 0.147 s | 0.158 s |

A short request takes the same time whatever came before it: 81 ms after
short requests and after long ones alike.

## Prefill attention

Burn's fused attention kernel once slowed down by a factor of about 100 past
128 keys on RADV (32 ms at 192 positions against 0.44 ms at 128, for 16 heads
of 128 in f16), and a prefill ran a matmul, a softmax and a matmul past 128
keys instead. cubek's attention no longer does: the prefill runs the fused
kernel at every length (`transformer::Attention::forward`), and on the BC-250
a 400-token prompt prefills in 0.18 s with the blocks, where the fused kernel
took 2.6 s before and the matmuls 0.33 s.

## Precision

Every GPU computes in f16 and the CPU in f32 (`engine::compute_dtype`).

A corpus of 31 requests, sent over the socket the way the daemon sends them
(the model card's examples, every styling, structure and context value,
dictation of the kind the daemon sends, and a 120-sentence transcript the
chunker cuts into four pieces), gave:

- **Burn against itself:** CUDA in f16, Vulkan in f16 and flex in f32 wrote
  the same text for all 31, the long transcript included.
- **Burn against candle:** 30 of 31 identical on CUDA, 29 of 31 on the CPU.
  candle's two builds disagree with each other on two. Its quantized matmuls
  quantize the activations to 8 bits as well, Q8_1 on CUDA and Q8_K on the
  CPU, where Burn multiplies dense dequantized weights in f16 or f32, so where
  a near-tie flips, Burn's text is the one the dequantized model writes.

| Input | candle CUDA | candle CPU | Burn, every build |
|---|---|---|---|
| `let's meet at half past two tomorrow uh actually make it three fifteen p m` | `Let's meet at 3:15pm.` | `Let's meet at 3:15pm tomorrow.` | `Let's meet at 3:15pm tomorrow.` |
| the cute-dog example, `formal` | `I am going to be late. …` | `Hmm, I am going to be late. …` | `I am going to be late. …` |
| `so for the trip we need to pack sunscreen …` | `So for the trip we need …` | `So for the trip, we need …` | `So for the trip we need …` |

The model card's BF16 outputs are the Burn column on the first two rows and
candle CPU's on the third.

- **f16 on flex** changed the punctuation of 3 of 30 short requests against
  f32, where CUDA's and Vulkan's f16 changed none: flex computes more of the
  pass in half precision than CubeCL's kernels, which accumulate in f32. With
  its slower prefill (below), that kept the CPU on f32.
- **RoPE.** candle's `quantized_qwen3` builds its rotary tables in f16, the
  dtype it reads from the GGUF's missing `general.dtype`; this port builds
  them in f32, as `transformers` does.

## Speed

Requests back to back, after the load's warm-up: the 30 short requests and
the long transcript. On a GPU, the minimum of three runs of each. On the CPU,
the better of two rounds for the short requests, and one round for the long
transcript.

| | candle CUDA | Burn CUDA | Burn Vulkan | candle CPU | Burn CPU (flex) |
|---|---:|---:|---:|---:|---:|
| first request after a load | 0.24 s | 0.06 s | 0.09 s | 1.7 s | 1.9 s |
| short request, median | 0.104 s | 0.110 s | 0.153 s | 1.9 s | 3.2 s |
| 30 short requests | 2.9 s | 3.0 s | 4.3 s | 56 s | 91 s |
| long transcript, four pieces | 22.2 s | 15.4 s | 22.0 s | 277 s | 490 s |
| load, kernel cache warm | 1.4 s | 3.0 s | 3.4 s | 1.2 s | 3.6 s |

candle has no warm-up. Its kernels are PTX, which the NVIDIA driver
translates on first use and caches under `$HOME/.nv`. With that cache off
(`CUDA_CACHE_DISABLE=1`), its load took 7.5 s and its first request 6.5 s.
The daemon's sandbox leaves `$HOME/.nv` read-only, so that is what candle paid
there on every load. This backend's kernels are already machine code in
CubeCL's own cache, so it turns the driver's cache off
(`docs/cuda-driver-cache.md`).

### The CPU

The flex build is the slow one: a 90-token prompt prefills in 0.6 s, against
candle's 1.3 s, but each token then takes 110–140 ms, against about 60 ms.

- **Why.** flex runs a matmul on one thread below 192³ multiply-adds, and
  every projection of a decode step is one row times a 1024- to 3072-wide
  weight, 1 to 3 million. So each token streams 1.8 GB of f32 weights
  through one core, and the output head's 0.6 GB on all of them; candle reads
  0.5 GB of Q4_K a token.
- **Column blocks.** Viewing each weight as column blocks, `[blocks, d_in,
  d_out / blocks]`, reaches flex's batch-parallel path. With 8 to 32 blocks
  a token took 129–171 ms instead of 109–118.
- **f16 weights** halve what a token streams: 76 ms a token, and 25% off the
  30 short requests, but the 90-token prefill took 1.45 s, and 3 of 30
  outputs changed (above).

## Memory

These were measured before the GPU builds kept the blocks (above), which
nearly halved what they hold idle on the BC-250.

GPU memory of the process, from `nvidia-smi`. Each Burn range has a later load
at its low end and a first load at its high end; a first load leaves
0.1 GiB more behind.

| | candle CUDA | Burn CUDA | Burn Vulkan |
|---|---:|---:|---:|
| idle after the load | 1.33 GiB | 2.05–2.15 GiB | 1.81–1.84 GiB |
| peak during requests | 1.97–2.15 GiB | 2.08–2.18 GiB | 1.84–1.88 GiB |
| peak of a first load | — | 4.12 GiB | 3.81 GiB |
| peak of a later load | 1.33 GiB | 2.05 GiB | 1.81 GiB |

The dense f16 weights are 1.5 GB where candle held 0.5 GB of Q4_K. The
key/value caches, sized for 2048 positions by the warm-up, take 235 MB more. A
first load's peak is CubeCL tuning: it allocates the buffers of every
candidate it benchmarks.

The load ends with a cleanup of the GPU's memory pools
(`Engine::load_tracked`), which hands back what the warm-up's prefills and
steps held and, on a first load, the buffers autotune benchmarked. And the
warm-up sizes the key/value caches for 2048 positions before its first
prompt (`Qwen3::reserve`), so they never grow and leave a smaller buffer
behind. With the blocks on the BC-250 (2026-12-15), the process's memory:

| | before | cleanup | cleanup and pre-sizing |
|---|---:|---:|---:|
| idle after a load | 1.24 GiB | 1.00 GiB | 0.78 GiB |
| peak during requests | 1.24 GiB | 1.23 GiB | 1.01 GiB |
| idle after a first load | 1.60 GiB | 0.85 GiB | 0.84–1.09 GiB |
| peak of a first load | 2.72 GiB | 2.72 GiB | 2.94 GiB |

- **The cleanup** takes a first load's idle memory from about 1.6 to
  0.85 GiB. The requests grow the pools back by about 230 MB, which they then
  keep, so after a warm load it saves little while serving (1.23 against
  1.24 GiB).
- **The pre-sizing** saves 0.22 GiB idle and while serving, at the same
  speed. It costs as much on a first load's peak, 2.94 GiB against 2.72,
  which comes in its first 2–7 s, likely because the 2048-position cache is
  allocated while the load's temporary buffers are still held.
- **A first load's idle memory** varies by 0.25 GiB from one run to the next.

The tuning now keeps within memory budgets (`engine::configure_kernel_cache`),
and a cleanup gives back what it left behind. On 2026-12-22 a first load on the
BC-250 peaked at 1.18 GiB, against 2.93 GiB for the build before, and left
0.80 GiB idle, against 1.09 GiB. On the RTX 3090 with CUDA the peak went from
3.22 to 1.29 GiB and the idle memory from 2.05 to 0.96 GiB.

On the CPU the process holds 3.1 GiB, the f32 weights, and peaks at 3.8 GiB
while it loads. candle's CPU build held 1.1–1.2 GiB.

## Kernel cache and load progress

The warm-up's progress is measured in kernel-cache entries, against a
per-accelerator estimate (`WARM_UP_CACHE_ENTRIES`), the larger of the counts
below. Each count is from a first load into an empty cache; they vary by a few
entries between runs. The larger figure in each range was measured while
other builds were using the CPU.

| Accelerator | entries | first load | later load | longest stall |
|---|---:|---:|---:|---:|
| CUDA, RTX 3090 | 1122–1131 | 181–223 s | 3.0 s | 6.9–8.1 s |
| Vulkan, RTX 3090 | 564–584 | 24–56 s | 3.3–3.4 s | 1.6–2.2 s |
| Metal, M2 | 322–324 | 31 s | 8.5 s | 3.4–3.5 s |
| ROCm, AMD BC-250 | 496–497 | 473 s | 15.6 s | 107.4–107.9 s |

The daemon fails a load whose step and progress stand still for 120 s. The
warm-up covers every prefill and decode window a request reaches
(`engine::WARM_UP_PROMPTS`), so no request after it compiles anything: the
first request after a load took 0.06 s on CUDA and 0.09 s on Vulkan. The
BC-250's longest stall comes within 13 s of the limit (see below).

## Building the kernels before the weights arrive

`POST /v1/prepare` (contract v4) builds the kernels from the two files the
manifest lists as the model's `prepare_files`, `config.json` and
`tokenizer.json`, while the GGUF downloads. It runs the load's warm-up on a
model with two decoder layers and every weight zero.

| | CUDA | Vulkan |
|---|---:|---:|
| prepare | 175 s | 23 s |
| load after it | 3.0 s | 3.1 s |
| peak during the prepare | 4.12 GiB | 3.86 GiB |
| left when the prepare hands over | 0.34 GiB | 0.09 GiB |
| load sent 10 s into the prepare, ready after | 176 s | 25 s |

- **The load after it** takes as long as a later load. It writes the 2 or 3
  entries the zero model did not reach.
- **A load sent during the prepare** waits for it and is ready when a load
  after it would have been.
- **The peak** is a plain first load's. The two-layer model holds 0.7 GB of
  weights to the real one's 1.5 GB, but it tunes the same full-size
  embedding, output head and prefills, and the tuning sets the peak. Unlike
  Voxtral's, this prepare buys time, not memory: the build runs while the
  484 MB file downloads.

## Apple Silicon

Measured on 2026-10-21 on a Mac mini (M2, 8 GB, macOS 27.0) with the same
requests. Memory is the process's physical footprint from `footprint`, which
counts the GPU's buffers: they share the 8 GB.

- **Output.** Metal in f16 wrote what CUDA writes for all 31 requests, the long
  transcript included, and the CPU build in f32 for all 30 short ones.
- **Requests after idle.** Requests after 15, 20 and 30 s of idle succeeded,
  in 0.31–0.33 s against 0.27 s back to back.

| | Metal | CPU (flex) |
|---|---:|---:|
| first request after a load | 0.28 s | 1.1 s |
| short request, median | 0.50 s | 1.8 s |
| 30 short requests | 13.8 s | 50 s |
| long transcript, four pieces | 66 s | — |
| load, kernel cache warm | 8.5 s | 2.1 s |
| load, kernel cache empty | 31 s | — |
| footprint after the load | 2.39–2.46 GiB | 3.86 GiB |
| footprint between requests | 1.88–1.94 GiB | 3.86 GiB |
| footprint peak of a first load | 4.42 GiB | — |

- **A warm load** spends 7.1 s of its 8.5 s in the warm-up: with the kernels
  cached, what is left is running the five prompts, on a GPU about a quarter
  as fast as the 3090 on these requests.
- **The CPU build** is faster here than on the Ryzen 9 5900X, 50 s against
  91 s for the 30 short requests.
- **A prepare** took 26 s and the load after it 4.5 s. It peaked at a
  4.24 GiB footprint and left 0.47 GiB when it handed over.

## ROCm on the AMD BC-250

Measured on 2026-10-22 on an AMD BC-250 (RDNA1, gfx1013, ROCm 7.2), which
shares 16 GB with its CPU, on its patched amdgpu driver
(`bc250_flush_pasid_kiq=0`). Memory is the driver's VRAM and GTT in use across
the system, less what was in use before the backend started.

- **Output.** ROCm in f16 wrote what CUDA writes for all 31 requests, the long
  transcript included.
- **Requests after idle.** Requests after 15, 20 and 30 s of idle succeeded,
  in 0.86–0.88 s against 0.85 s back to back.

| | ROCm |
|---|---:|
| first request after a load | 0.86 s |
| short request, median | 0.96 s |
| 30 short requests | 28 s |
| long transcript, four pieces | 266 s |
| load, kernel cache warm | 15.6 s |
| load, kernel cache empty | 473 s |
| GPU memory, idle | 2.16–2.18 GiB |
| GPU memory, peak during requests | 2.19 GiB |
| GPU memory, peak of a first load | 4.08 GiB |

- **The longest stall**, 107–108 s on a first load and on a prepare, is one
  autotune: the prefill's attention at 1024 positions. RDNA1 has no f16
  matrix instructions, so the tuner's first candidate is the flash `unit`
  kernel, which CubeCL compiles through LLVM on the board's slow CPU, and
  nothing reaches the cache until the tune ends. It is within 13 s of the
  daemon's 120 s; Voxtral's longest on the board was 105.8 s.
- **A warm load** spends 13.7 s of its 15.6 s in the warm-up.
- **A prepare** took 460 s and the load after it 15.6 s. It peaked at 3.98 GiB
  and left 0.27 GiB when it handed over.
- **Four backends at once**, as the E2E test starts them, ran CubeCL's
  throughput probe out of memory: `hipMalloc` refused its 1 GiB buffers 11
  times. The tuner carried on and every test passed. A single backend hit
  none.

## The long transcript

The 120-sentence transcript the E2E test sends is cut into four pieces, and
both candle and Burn decode two of them to the 1024-token cap, repeating a
dozen of the sentences: 11,664 characters came back for 9,972, identical
between the two. That is the model running on past the end of a repetitive
piece, not the port.

A piece whose decode never ends its turn now comes back as it went in, so
those two pieces are returned uncleaned: 9,731 characters for 9,972. The same
holds for the shorter loop a take cut off mid-sentence falls into ("…is to
allow users to allow them to allow them…"), which is stopped once a cycle of
up to 16 tokens has repeated across 32, rather than at the cap.

## Provenance of details kept from the candle backend

- `src/prompt.rs` and `src/chunk.rs` are unchanged.
- `INPUT_TOKEN_BUDGET`, `MAX_NEW_TOKENS`, the per-piece cap of twice the
  prompt plus 64, the stop tokens and the trimming of the output are the
  candle backend's.
