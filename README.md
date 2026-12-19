# Super Voice — S1-mini backend

[![coverage](https://img.shields.io/endpoint?url=https://super-libre.github.io/super-voice-s1-mini/coverage.json)](https://super-libre.github.io/super-voice-s1-mini/)

[S1-mini by Superwhisper](https://huggingface.co/superwhisper/s1-mini), a
0.6B-parameter text normalizer, as a post-processor backend for
[Super Voice](https://github.com/jorge-menjivar/super-voice). It rewrites a
finished transcript as clean written text: fillers and false starts go,
punctuation and casing are applied, and numbers and dates come out written.
English only, on Linux and macOS, on the CPU or on any GPU that CUDA, ROCm,
Vulkan or Metal can drive.

## What it is

The Super Voice daemon does not compile model inference in-tree. It discovers
backends on disk and drives each one over a `/v1` HTTP contract on a Unix
socket. This is one such backend: a single Rust binary that runs the model
through [Burn](https://github.com/tracel-ai/burn) and answers
`POST /v1/process`.

## Weights

The daemon downloads one model, `s1-mini`: Superwhisper's Q4_K_M GGUF
(484 MB), with the tokenizer and `config.json` from the model's repository,
pinned by revision and SHA-256 in `backend.toml`. The files go in
`models/s1-mini/`. Versions up to 0.2.2 named the model `s1-mini-q4_k_m` and
kept it in `models/s1-mini-q4_k_m/`, so an install updated from one of them
downloads the files again (0.48 GB).

- **On a GPU**, the file's Q4_K and Q6_K blocks stay on the device as the file
  stores them, and the kernels compute with them directly. Each decode step is
  captured once per attention window and replayed as one submission. On an AMD
  BC-250 with the Vulkan build, the process holds 0.78 GiB idle and 1.01 GiB
  while serving, and up to 2.94 GiB for a few seconds during a first load,
  while it compiles and tunes its kernels (`docs/port-notes.md`).
- **On the CPU**, the blocks are dequantized to f32 as the file loads; the
  process holds about 3.1 GiB.

## Environment variables

The daemon sets `SUPER_VOICE_BACKEND_SOCKET`, `SUPER_VOICE_BACKEND_DIR` and
`SUPER_VOICE_BACKEND_CACHE_DIR` (or their `SUPER_STT_` spellings). These are
for testing and comparison; leave them unset for the defaults.

| variable | values | effect |
|---|---|---|
| `S1_MINI_WEIGHTS` | `dense` | On a GPU, loads the weights dequantized to f16 instead of keeping the blocks. The CPU build always runs dense. |
| `RUST_LOG` | an `env_logger` filter | Log level, `info` by default. |
| `CUDA_CACHE_DISABLE` | `0` or `1` | The NVIDIA driver's own kernel cache, which a CUDA build turns off: `1` unless set (`docs/cuda-driver-cache.md`). |

`super-voice-backend-s1-mini --built-for` prints the accelerator the binary was
built with (`cpu`, `cuda`, `rocm`, `vulkan` or `metal`) and exits. `just stage`
writes it into the `build.json` it puts beside the staged binary.

## License

GPL-3.0-only. See `LICENSE`, and `NOTICE` for the third-party work this
backend derives from. The model the daemon fetches at runtime, S1-mini
by Superwhisper, derives from Qwen3-0.6B and is under Apache 2.0 with a naming
term: anything that uses it must keep identifying it as "S1-mini" by
"Superwhisper". See the
[model license](https://huggingface.co/superwhisper/s1-mini/blob/main/LICENSE).
