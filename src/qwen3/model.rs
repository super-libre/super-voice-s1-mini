// SPDX-License-Identifier: GPL-3.0-only
//! The language model: the token embedding, the decoder stack and the output
//! head, and greedy decoding over them.
//!
//! A request is one prompt, prefilled up to [`MAX_PREFILL_PIECE`] positions at
//! a time, then decoded a token at a time until an end-of-turn token.
//!
//! Decoding a token is one pass of the decoder on one row, a few hundred small
//! kernels, and launching them one at a time is most of what it costs on a
//! GPU. So the step is captured as a graph and replayed: the token and its
//! position are read from a device buffer the host rewrites in place, and the
//! key/value cache is preallocated so that the step's shapes do not change
//! with the position.
//!
//! The captured step only reads the cache. Burn writes nothing in place while
//! it captures, so a step that stored its keys and values would store them in
//! a buffer of its own, and every replay would read the cache as it was at the
//! capture. The step returns them instead, with its greedy choice, and the host
//! stores them at the token's position after each replay, one write outside
//! the graph that lands in place. On a device without graph support the same
//! closure simply runs again.
//!
//! The host reads each choice back, to see whether it ended the turn, but the
//! device does not wait for that round trip: the choice is copied into the next
//! step's inputs on the device, and that step is queued before the host has
//! the choice. A step queued after the one that ended the turn is wasted and,
//! once the warm-up has captured every window, leaves nothing behind but keys
//! and values past the request's end, which nothing reads. See
//! [`Qwen3::generate`].
//!
//! Every shape here is bucketed, because CubeCL compiles and tunes per shape:
//! the prompt is padded at its end to a power of two for the prefill, and a
//! step attends over a power-of-two window of the cache: one captured step per
//! window, all reading the same cache. See [`Decoder`].
//!
//! Taken from the Qwen ASR backend's `src/qwen3/model.rs`, with the audio
//! tower and the splice of its output into the prompt taken out.

// `slice_assign` takes one range per dimension, in an array: one for a one-dimensional tensor.
#![allow(clippy::single_range_in_vec_init)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::ControlFlow;
use std::rc::Rc;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use burn::module::{ModuleMapper, Param};
use burn::prelude::*;
use burn::tensor::{DType, Graph, capture, f16};
use burn_std::RuntimeKind;
use burn_store::ModuleSnapshot;

use crate::gguf::Gguf;
use crate::qwen3::config::TextConfig;
use crate::qwen3::kquant::{QEmbedding, QLinear, Weights};
use crate::qwen3::transformer::{Transformer, TransformerState};
use crate::qwen3::{Kernels, checkpoint, keeps_blocks, linear_config, linear_layout};

/// The module tree the checkpoint's tensors are applied to, by the paths
/// [`checkpoint`] names them with.
#[derive(Module, Debug)]
struct Model {
    embed_tokens: QEmbedding,
    transformer: Transformer,
    lm_head: QLinear,
}

impl Model {
    /// The tree `cfg` describes, its projections, embedding and head kept as
    /// `weights` says and its decoder running `kernels`; a table of blocks
    /// unpacks into `dtype`.
    fn init(
        cfg: &TextConfig,
        weights: Weights<'_>,
        kernels: Kernels,
        dtype: DType,
        device: &Device,
    ) -> Self {
        let head = linear_config(cfg.hidden_size, cfg.vocab_size, device).with_bias(false);
        Self {
            embed_tokens: QEmbedding::init(
                cfg.vocab_size,
                cfg.hidden_size,
                "token_embd.weight",
                weights,
                dtype,
                device,
            ),
            transformer: Transformer::init(cfg, weights, kernels, device),
            lm_head: QLinear::init(&head, "output.weight", weights, device),
        }
    }
}

/// Replaces every float parameter with zeros of its shape in `dtype`, made the
/// way the store makes a loaded one, and without initializing it first.
struct Zeros {
    dtype: DType,
}

impl ModuleMapper for Zeros {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.lazy_shape();
        let device = param.lazy_device();
        let data = if self.dtype == DType::F16 {
            TensorData::zeros::<f16, _>(shape)
        } else {
            TensorData::zeros::<f32, _>(shape)
        };
        let id = param.id;
        param.transform_for_load(Tensor::from_data(data, (&device, self.dtype)), id)
    }
}

/// What the captured decode steps read besides the model, shared by all of
/// them and by the host, which writes both between replays.
struct StepState {
    transformer: TransformerState,
    /// The token a step feeds and its position, (2).
    inputs: Tensor<1, Int>,
}

/// What a decode step returns: the token it chose, (1), and the keys and
/// values of the token it fed, for the host to store.
type StepOutput = (Tensor<1, Int>, Tensor<4>);

/// A captured decode step.
type Step = Graph<StepOutput, Box<dyn FnMut() -> StepOutput>>;

/// The decode steps: one captured per attention window, all over the same
/// cache.
///
/// A step's shape is fixed by the window it attends over, not by the
/// position it feeds, so a handful of windows — powers of two from
/// [`MIN_WINDOW`] — serve every position, and the warm-up compiles, tunes and
/// captures each of them before the first request. The warm-up sizes the
/// cache for the largest window up front ([`Qwen3::reserve`]: 2048 positions
/// for S1-mini's requests); past that it grows by doubling, which no request
/// reaches today. A grown cache has moved, and every step captured over the
/// old one is captured again, lazily.
struct Decoder {
    state: Rc<RefCell<StepState>>,
    steps: HashMap<usize, Step>,
    /// How many steps were captured, recaptures included.
    #[cfg(test)]
    captures: usize,
}

/// The smallest attention window a decode step uses.
const MIN_WINDOW: usize = 256;

/// The window a step at `pos` attends over: the smallest power of two that
/// holds its position, and at least [`MIN_WINDOW`].
pub fn window_for(pos: usize) -> usize {
    (pos + 1).next_power_of_two().max(MIN_WINDOW)
}

/// The shortest prompt the prefill runs on.
const MIN_PREFILL: usize = 64;

/// The length a prompt of `len` tokens is padded to for the prefill: a power
/// of two, so that the prefill's shapes are a handful the warm-up covers
/// rather than one per request. The padding goes at the end, where causal
/// attention never sees it and the decode steps overwrite or mask it.
pub fn prefill_len(len: usize) -> usize {
    len.next_power_of_two().max(MIN_PREFILL)
}

/// The most positions the prefill runs at once; a longer prompt goes through
/// in pieces at increasing offsets, which computes the same. Only memory rides
/// on it, and no prompt the chunker makes is this long.
const MAX_PREFILL_PIECE: usize = 1024;

/// A loaded Qwen3 checkpoint.
pub struct Qwen3 {
    model: Model,
    /// Built on the first request and kept for the next, whose prefill simply
    /// overwrites the caches from position 0.
    decoder: Option<Decoder>,
    config: TextConfig,
    device: Device,
    dtype: DType,
}

// The graph and the modules have nothing printable; the configuration and the
// placement are what a log wants.
impl std::fmt::Debug for Qwen3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3")
            .field("config", &self.config)
            .field("decode_capacity", &self.decode_capacity())
            .field("device", &self.device)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}

impl Qwen3 {
    /// Builds the model `config` describes from the tensors of `gguf`. On a
    /// GPU its projections, embedding and head stay Q4_K and Q6_K blocks (see
    /// [`crate::qwen3::kquant`]) and the rest is dequantized into `dtype`; on
    /// the CPU every tensor is dequantized. `read` counts the file's bytes as
    /// they are read.
    ///
    /// # Errors
    /// If the configuration describes a model this port does not implement,
    /// the file is not a Qwen3 checkpoint, a tensor cannot be read, or the
    /// tensors do not fill every parameter exactly.
    pub fn load(
        config: &TextConfig,
        gguf: &Arc<Gguf>,
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
    ) -> Result<Self, String> {
        let blocks = keeps_blocks(device);
        Self::load_as(config, gguf, dtype, device, read, blocks, Kernels::Fused)
    }

    /// [`Self::load`], with the matrices kept as blocks or not, and running
    /// `kernels`.
    fn load_as(
        config: &TextConfig,
        gguf: &Arc<Gguf>,
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
        blocks: bool,
        kernels: Kernels,
    ) -> Result<Self, String> {
        config.validate()?;
        if let Some(architecture) = &gguf.architecture
            && architecture != "qwen3"
        {
            return Err(format!("the checkpoint is a {architecture}, not a qwen3"));
        }
        // The weights go to the persistent pool: exact-fit slices that live
        // for the process. In the dynamic pools they would share pages with
        // the activations, and those pools keep whatever the worst moment of
        // a workload asked for.
        let model = device.memory_persistent_allocations((), |()| {
            let source = checkpoint::GgufBlocks::new(gguf, read);
            let weights = if blocks {
                Weights::Blocks(&source)
            } else {
                Weights::Dense
            };
            let mut model = Model::init(config, weights, kernels, dtype, device);
            if blocks {
                source.finish()?;
            }
            let tensors = checkpoint::tensors(gguf, linear_layout(device), dtype, blocks, read);
            let result = model.apply(tensors, None, None, false);
            checkpoint::check(&result).map(|()| model)
        })?;
        Ok(Self::assemble(model, config, dtype, device))
    }

    /// The model `config` describes with every weight zero, in `dtype`: the
    /// shapes, dtypes and layouts of a loaded one, so it runs the same kernels
    /// without the checkpoint. Unlike [`Self::load`]'s, its weights live in
    /// the pools a cleanup hands back to the driver.
    ///
    /// # Errors
    /// If the configuration describes a model this port does not implement.
    pub fn zeroed(config: &TextConfig, dtype: DType, device: &Device) -> Result<Self, String> {
        config.validate()?;
        let weights = if keeps_blocks(device) {
            Weights::Blocks(&checkpoint::ZeroBlocks)
        } else {
            Weights::Dense
        };
        let model =
            Model::init(config, weights, Kernels::Fused, dtype, device).map(&mut Zeros { dtype });
        Ok(Self::assemble(model, config, dtype, device))
    }

    fn assemble(mut model: Model, config: &TextConfig, dtype: DType, device: &Device) -> Self {
        model.transformer.pack();
        Self {
            model,
            decoder: None,
            config: config.clone(),
            device: device.clone(),
            dtype,
        }
    }

    /// The device the model runs on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The positions the decode's cache holds, once a request or
    /// [`Self::reserve`] has made one.
    fn decode_capacity(&self) -> Option<usize> {
        self.decoder
            .as_ref()
            .map(|d| d.state.borrow().transformer.capacity())
    }

    fn embed(&self, ids: &[u32]) -> Tensor<3> {
        let len = ids.len();
        let ids: Vec<i64> = ids.iter().map(|&id| i64::from(id)).collect();
        let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, len]), &self.device);
        self.model.embed_tokens.forward(ids)
    }

    /// Decodes greedily after `prompt` until one of `eos` or `max_new_tokens`
    /// tokens.
    ///
    /// `on_token` sees every token as it is chosen, the ending one excluded,
    /// and [`ControlFlow::Break`] ends the decoding after it — how a cancel
    /// stops paying for the rest of a request. Returns the tokens chosen,
    /// without the ending one.
    ///
    /// # Panics
    /// If `prompt` is empty, or the device fails a read.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos: &[u32],
        mut on_token: impl FnMut(u32) -> ControlFlow<()>,
    ) -> Vec<u32> {
        let len = prompt.len();
        assert!(len > 0, "an empty prompt has nothing to decode after");
        let padded = prefill_len(len);
        let embeds = self.embed(prompt);
        let embeds = if padded > len {
            let hidden = self.config.hidden_size;
            let padding = Tensor::zeros([1, padded - len, hidden], (&self.device, self.dtype));
            Tensor::cat(vec![embeds, padding], 1)
        } else {
            embeds
        };
        // The prefill writes every padded position, and the first step
        // attends over its window.
        self.ensure_capacity(padded.max(window_for(len)));

        let first = {
            let decoder = self.decoder.as_ref().expect("just ensured");
            let mut shared = decoder.state.borrow_mut();
            let state = &mut shared.transformer;
            let mut last = None;
            for start in (0..padded).step_by(MAX_PREFILL_PIECE) {
                let n = MAX_PREFILL_PIECE.min(padded - start);
                let hidden = self.model.transformer.forward(
                    embeds.clone().narrow(1, start, n),
                    start,
                    state,
                );
                if (start..start + n).contains(&(len - 1)) {
                    last = Some(hidden.narrow(1, len - 1 - start, 1));
                }
            }
            let last = last.expect("the last position lies in some piece");
            read_token(&self.model.lm_head.forward(last).argmax(2).reshape([1]))
        };

        let mut tokens = Vec::new();
        let mut token = first;
        // The step already running at the next position, fed the choice the
        // last one left on the device, and the choice it leaves there.
        let mut ahead: Option<Tensor<1, Int>> = None;
        while !eos.contains(&token) {
            tokens.push(token);
            if on_token(token).is_break() || tokens.len() >= max_new_tokens {
                break;
            }
            // The token just chosen is fed at the position after the prompt
            // and every token before it.
            let pos = len + tokens.len() - 1;
            let next = match ahead.take() {
                Some(next) => next,
                None => self.enqueue_step(pos, Fed::Host(token)),
            };
            // Read before the next step is queued: that step writes the same
            // output buffer, and the copy runs in stream order.
            let read = start_read(next.clone());
            // The step after is queued before the host knows what this one
            // chose, so the device never waits on the round trip. It is wasted
            // when the choice ends the turn or the request is cancelled, and
            // skipped when the cap ends the decode after this choice anyway.
            if tokens.len() + 1 < max_new_tokens {
                ahead = Some(self.enqueue_step(pos + 1, Fed::Device(next)));
            }
            token = finish_read(read);
        }
        tokens
    }

    /// [`Self::generate`] one operation at a time: no padding, no capture,
    /// and a cache of exactly the positions it needs. What the captured path
    /// must agree with.
    #[cfg(test)]
    pub fn generate_plain(&self, prompt: &[u32], max_new_tokens: usize, eos: &[u32]) -> Vec<u32> {
        let len = prompt.len();
        let mut state =
            TransformerState::new(&self.config, len + max_new_tokens, self.dtype, &self.device);
        let hidden = self
            .model
            .transformer
            .forward(self.embed(prompt), 0, &mut state);
        let mut logits = self.model.lm_head.forward(hidden.narrow(1, len - 1, 1));
        let mut chosen = Vec::new();
        loop {
            let token = read_token(&logits.argmax(2).reshape([1]));
            if eos.contains(&token) {
                break;
            }
            chosen.push(token);
            if chosen.len() >= max_new_tokens {
                break;
            }
            let hidden = self.model.transformer.forward(
                self.embed(&[token]),
                len + chosen.len() - 1,
                &mut state,
            );
            logits = self.model.lm_head.forward(hidden);
        }
        chosen
    }

    /// Sizes the cache for `positions` up front, so that a request reaching
    /// them never grows it. A grown cache leaves its old buffer in the memory
    /// pool, which keeps it for the process.
    pub fn reserve(&mut self, positions: usize) {
        self.ensure_capacity(positions);
    }

    /// Makes sure the cache holds at least `needed` positions, growing it —
    /// and dropping every captured step, which reads the old one — when it
    /// does not.
    fn ensure_capacity(&mut self, needed: usize) {
        let capacity = needed.next_power_of_two();
        match &mut self.decoder {
            Some(decoder) if decoder.state.borrow().transformer.capacity() >= needed => {}
            Some(decoder) => {
                // The steps replay against the old cache, so they go before it
                // moves.
                decoder.steps.clear();
                decoder.state.borrow_mut().transformer.grow(capacity);
            }
            None => {
                self.decoder = Some(Decoder {
                    state: Rc::new(RefCell::new(StepState {
                        transformer: TransformerState::new(
                            &self.config,
                            capacity,
                            self.dtype,
                            &self.device,
                        ),
                        inputs: Tensor::zeros([2], &self.device),
                    })),
                    steps: HashMap::new(),
                    #[cfg(test)]
                    captures: 0,
                });
            }
        }
    }

    /// Each captured step's window and how it replays: `None` as one
    /// dispatch, or why it re-runs its closure instead.
    #[cfg(all(
        test,
        any(
            feature = "cuda",
            feature = "rocm",
            feature = "metal",
            feature = "vulkan"
        )
    ))]
    fn step_replays(&self) -> Vec<(usize, Option<String>)> {
        let mut replays: Vec<_> = self
            .decoder
            .iter()
            .flat_map(|decoder| &decoder.steps)
            .map(|(&window, step)| (window, step.capture_error().map(|e| format!("{e:?}"))))
            .collect();
        replays.sort();
        replays
    }

    /// Queues the step that feeds `token` at `pos`, and returns the token it
    /// chooses, on the device: an output of the captured step, which the next
    /// step overwrites, so it is read, or fed, before that one is queued.
    fn enqueue_step(&mut self, pos: usize, token: Fed) -> Tensor<1, Int> {
        let window = window_for(pos);
        self.ensure_capacity(window);
        let pos = i64::try_from(pos).expect("a position fits in an i64");
        let inputs = match token {
            Fed::Host(token) => Tensor::<1, Int>::from_data([i64::from(token), pos], &self.device),
            Fed::Device(token) => Tensor::cat(
                vec![token, Tensor::<1, Int>::from_data([pos], &self.device)],
                0,
            ),
        };
        let decoder = self.decoder.as_mut().expect("just ensured");
        // In place: the buffer is what the captured steps read.
        decoder
            .state
            .borrow_mut()
            .inputs
            .inplace(|buffer| buffer.slice_assign([0..2], inputs.clone()));
        let (next, kv) = match decoder.steps.entry(window) {
            // Safety: every buffer the step reads or writes is kept alive by
            // the shared state, by the modules its closure owns or by the
            // graph, the writes before and after go through the same device
            // client and stream as the replay, and nothing else touches those
            // buffers meanwhile.
            Entry::Occupied(mut step) => unsafe { step.get_mut().replay() }.clone(),
            // A capture ends by running the step once, on the inputs just
            // written.
            Entry::Vacant(slot) => {
                #[cfg(test)]
                {
                    decoder.captures += 1;
                }
                slot.insert(capture_step(
                    &self.model,
                    &decoder.state,
                    window,
                    &self.device,
                ))
                .output()
                .clone()
            }
        };
        // Also in place, for the steps to read it at the next position. The
        // position is read from this step's own inputs, not from the shared
        // buffer, which the next step overwrites: a tensor written before a
        // replay keeps its value through it, as CubeCL hands a replay none of
        // the memory it gave out since the capture.
        decoder
            .state
            .borrow_mut()
            .transformer
            .store(kv, inputs.narrow(0, 1, 1));
        next
    }
}

/// The token a decode step is fed.
// One lives at a time, for the call it is passed to.
#[allow(clippy::large_enum_variant)]
enum Fed {
    /// Chosen by the host: the prefill's choice.
    Host(u32),
    /// The choice the previous step left on the device, (1).
    Device(Tensor<1, Int>),
}

/// Starts reading `token` now, in stream order: an ordinary read copies the
/// bytes only once they are first looked at, after whatever was queued
/// meanwhile, the next step included.
fn start_read(
    token: Tensor<1, Int>,
) -> impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>> {
    // Eager reads are what a backend serving an async runtime does.
    eager_reads(|| token.into_data_async())
}

/// Held while [`eager_reads`] has every read of the process declared eager:
/// the kind is one process-wide switch, so two threads flipping it at once
/// would interleave, one's restore ending the other's eager read early or
/// leaving every read eager for good.
static EAGER_READS: Mutex<()> = Mutex::new(());

/// Runs `read` with the reads it starts declared eager, then puts back the
/// kind it found, on a panic too.
///
/// A per-read way to ask for an eager read in Burn, an option on
/// `into_data_async` or a method of its own, would replace this flip of a
/// global.
fn eager_reads<T>(read: impl FnOnce() -> T) -> T {
    /// Restores the kind when dropped, before it releases the lock.
    struct Restore {
        kind: RuntimeKind,
        _held: MutexGuard<'static, ()>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            burn_std::set_runtime_kind(self.kind);
        }
    }
    // A thread that panicked holding the lock has already put the kind back.
    let held = EAGER_READS.lock().unwrap_or_else(PoisonError::into_inner);
    let _restore = Restore {
        kind: burn_std::runtime_kind(),
        _held: held,
    };
    burn_std::set_runtime_kind(RuntimeKind::Async);
    read()
}

/// The token `read` was started on.
fn finish_read(
    read: impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>>,
) -> u32 {
    let data = burn::tensor::read_sync(read).expect("the device reads back a token");
    let value = data
        .iter::<i64>()
        .next()
        .expect("a token tensor holds one value");
    u32::try_from(value).expect("a token id is a vocabulary index")
}

/// Captures the decode step attending over `window` positions of the cache in
/// `state`.
fn capture_step(
    model: &Model,
    state: &Rc<RefCell<StepState>>,
    window: usize,
    device: &Device,
) -> Step {
    let model = model.clone();
    let state = Rc::clone(state);
    let mut run: Box<dyn FnMut() -> StepOutput> = Box::new(move || {
        let state = &*state.borrow();
        let token = state.inputs.clone().narrow(0, 0, 1).reshape([1, 1]);
        let pos = state.inputs.clone().narrow(0, 1, 1);
        let xs = model.embed_tokens.forward(token);
        let (hidden, kv) = model
            .transformer
            .forward_at(xs, &pos, &state.transformer, window);
        let next = model.lm_head.forward(hidden).argmax(2).reshape([1]);
        (next, kv)
    });
    // Compiled and autotuned outside the capture: tuning allocates the buffers
    // of every candidate it benchmarks, which a capture would keep. The step
    // writes nothing, so running it is harmless.
    let _ = run().0.into_data();
    capture(device, run)
}

/// The token in `token`, (1), read back at once.
fn read_token(token: &Tensor<1, Int>) -> u32 {
    let value = token
        .clone()
        .into_data()
        .iter::<i64>()
        .next()
        .expect("a token tensor holds one value");
    u32::try_from(value).expect("a token id is a vocabulary index")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;

    /// The fixture, loaded straight from its files in `dtype`.
    fn load(dtype: DType) -> Qwen3 {
        let backend = fixture::backend();
        let config: TextConfig = serde_json::from_value(fixture::config()).unwrap();
        let gguf = Arc::new(Gguf::open(&backend.model_dir().join(fixture::GGUF)).unwrap());
        let read = Arc::default();
        let model =
            Qwen3::load(&config, &gguf, dtype, &crate::qwen3::test_device(), &read).unwrap();
        let total: usize = gguf
            .tensors
            .iter()
            .map(crate::gguf::TensorInfo::byte_len)
            .sum();
        assert_eq!(
            read.load(std::sync::atomic::Ordering::Relaxed),
            total as u64
        );
        model
    }

    const PROMPT: &[u32] = &[257, 115, 104, 105, 258, 97, 98];

    /// The bucketed decode, and a decode far enough to grow its caches past
    /// the first window, choose the tokens a plain step-by-step decode does.
    #[test]
    fn the_bucketed_decode_matches_the_plain_one() {
        let mut model = load(DType::F32);
        let steps = 300;
        let mut seen = Vec::new();
        let bucketed = model.generate(PROMPT, steps, &[], |t| {
            seen.push(t);
            ControlFlow::Continue(())
        });
        assert_eq!(bucketed.len(), steps);
        assert_eq!(seen, bucketed);
        // Noise, but not one token over and over: the comparisons below
        // would hold of that trivially.
        let distinct: std::collections::HashSet<u32> = bucketed.iter().copied().collect();
        assert!(distinct.len() > 10, "{bucketed:?}");
        let plain = model.generate_plain(PROMPT, steps, &[]);
        assert_eq!(plain, bucketed);
        assert!(format!("{model:?}").contains("decode_capacity"));

        // An ending token ends it, and is not returned.
        let eos = bucketed[5];
        let first = bucketed.iter().position(|&t| t == eos).unwrap();
        let ended = model.generate(PROMPT, steps, &[eos], |_| ControlFlow::Continue(()));
        assert_eq!(ended[..], bucketed[..first]);
        assert_eq!(model.generate_plain(PROMPT, steps, &[eos]), ended);

        // The step queued past the ending token changes nothing for the next
        // request, and a cap ends the decode exactly where it says.
        for cap in [1, 2, 3, 40] {
            let capped = model.generate(PROMPT, cap, &[], |_| ControlFlow::Continue(()));
            assert_eq!(capped[..], bucketed[..cap], "cap {cap}");
        }
    }

    /// A prompt longer than the prefill runs at once goes through in pieces,
    /// and decodes as the plain path does.
    #[test]
    fn a_long_prompt_prefills_in_pieces() {
        let mut model = load(DType::F32);
        let prompt: Vec<u32> = (0..MAX_PREFILL_PIECE + 40)
            .map(|i| u32::try_from(i % 250).unwrap())
            .collect();
        let bucketed = model.generate(&prompt, 6, &[], |_| ControlFlow::Continue(()));
        assert_eq!(model.generate_plain(&prompt, 6, &[]), bucketed);
    }

    #[test]
    fn a_break_ends_the_decode_after_that_token() {
        let mut model = load(DType::F32);
        let mut count = 0;
        let tokens = model.generate(PROMPT, 50, &[], |_| {
            count += 1;
            if count == 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert_eq!(tokens.len(), 3);
    }

    /// The logits after one pass over `prompt`: through the matvec on a GPU
    /// when `prompt` is one token, through the prefill's matmuls otherwise.
    fn logits(model: &Qwen3, prompt: &[u32]) -> Vec<f32> {
        let mut state =
            TransformerState::new(&model.config, prompt.len(), model.dtype, &model.device);
        let hidden = model
            .model
            .transformer
            .forward(model.embed(prompt), 0, &mut state);
        let last = hidden.narrow(1, prompt.len() - 1, 1);
        model
            .model
            .lm_head
            .forward(last)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()
    }

    /// On a GPU, a model whose matrices stay blocks computes what the same
    /// checkpoint dequantized computes: the prefill (a matmul over unpacked
    /// rows) and the decode (the matvec kernel) both.
    #[cfg(any(
        feature = "cuda",
        feature = "rocm",
        feature = "metal",
        feature = "vulkan"
    ))]
    #[test]
    fn blocks_compute_what_the_dequantized_weights_compute() {
        let backend = fixture::backend();
        let config: TextConfig = serde_json::from_value(fixture::config()).unwrap();
        let gguf = Arc::new(Gguf::open(&backend.model_dir().join(fixture::GGUF)).unwrap());
        let device = crate::qwen3::test_device();
        let load = |blocks| {
            let read = Arc::default();
            Qwen3::load_as(
                &config,
                &gguf,
                DType::F32,
                &device,
                &read,
                blocks,
                Kernels::Fused,
            )
            .unwrap()
        };
        let (dense, blocks) = (load(false), load(true));
        // A prompt of one token decodes through the matvec, a longer one
        // prefills through the unpacked matrices.
        for prompt in [&PROMPT[..1], PROMPT] {
            let (want, got) = (logits(&dense, prompt), logits(&blocks, prompt));
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * scale.max(1.0),
                    "{} tokens, logit {i}: {g} {w}",
                    prompt.len()
                );
            }
        }
    }

    /// The fused kernels compute what the composed operations they replace
    /// compute: the fused projections, the gated down projection, the
    /// hidden norms' `rms_norm` and the head norms' `norm_rope`, in a decode's
    /// one row and in a prefill. The CPU build runs the composed operations
    /// either way, so this holds trivially there; it is a GPU's test.
    #[test]
    fn the_fused_kernels_compute_what_the_composed_ones_compute() {
        let backend = fixture::backend();
        let config: TextConfig = serde_json::from_value(fixture::config()).unwrap();
        let gguf = Arc::new(Gguf::open(&backend.model_dir().join(fixture::GGUF)).unwrap());
        let device = crate::qwen3::test_device();
        let load = |kernels| {
            let (read, blocks) = (Arc::default(), keeps_blocks(&device));
            Qwen3::load_as(&config, &gguf, DType::F32, &device, &read, blocks, kernels).unwrap()
        };
        let (composed, fused) = (load(Kernels::Composed), load(Kernels::Fused));
        for prompt in [&PROMPT[..1], PROMPT] {
            let (want, got) = (logits(&composed, prompt), logits(&fused, prompt));
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * scale.max(1.0),
                    "{} tokens, logit {i}: {g} {w}",
                    prompt.len()
                );
            }
        }
    }

    /// A request inside the positions [`Qwen3::reserve`] sized the cache for
    /// neither grows it nor captures a step again, where the same request on
    /// a cache it outgrows does both.
    #[test]
    fn a_request_inside_the_reserve_neither_grows_nor_recaptures() {
        // From the first window into the second.
        let steps = MIN_WINDOW + 40;
        let request = |model: &mut Qwen3| {
            model.generate(PROMPT, steps, &[], |_| ControlFlow::Continue(()));
        };
        let windows = |model: &Qwen3| {
            let decoder = model.decoder.as_ref().expect("a decoder");
            let mut windows: Vec<usize> = decoder.steps.keys().copied().collect();
            windows.sort_unstable();
            (windows, decoder.captures)
        };

        let mut reserved = load(DType::F32);
        reserved.reserve(2 * MIN_WINDOW);
        assert_eq!(reserved.decode_capacity(), Some(2 * MIN_WINDOW));
        for _ in 0..2 {
            request(&mut reserved);
            assert_eq!(reserved.decode_capacity(), Some(2 * MIN_WINDOW));
            // Each window captured once, by the first request.
            assert_eq!(windows(&reserved), (vec![MIN_WINDOW, 2 * MIN_WINDOW], 2));
        }

        // Without the reserve, the first request grows the cache and drops
        // the first window's step, which the next request captures again.
        let mut grown = load(DType::F32);
        request(&mut grown);
        assert_eq!(grown.decode_capacity(), Some(2 * MIN_WINDOW));
        assert_eq!(windows(&grown), (vec![2 * MIN_WINDOW], 2));
        request(&mut grown);
        assert_eq!(windows(&grown), (vec![MIN_WINDOW, 2 * MIN_WINDOW], 3));
    }

    /// A read started in stream order leaves the process's runtime kind as it
    /// found it.
    #[test]
    fn a_read_restores_the_runtime_kind() {
        let before = runtime_kind();
        let token = Tensor::<1, Int>::from_data([7i64], &crate::qwen3::test_device());
        assert_eq!(finish_read(start_read(token)), 7);
        assert_eq!(runtime_kind(), before);
    }

    /// A panic while the reads are declared eager puts the kind back too, and
    /// the lock it poisoned still serves the next read.
    #[test]
    fn a_panic_while_reading_restores_the_runtime_kind() {
        let before = runtime_kind();
        let panicked = std::panic::catch_unwind(|| {
            eager_reads(|| {
                assert_eq!(burn_std::runtime_kind(), RuntimeKind::Async);
                panic!("a read failed");
            });
        });
        assert!(panicked.is_err());
        assert_eq!(runtime_kind(), before);
        let token = Tensor::<1, Int>::from_data([7i64], &crate::qwen3::test_device());
        assert_eq!(finish_read(start_read(token)), 7);
        assert_eq!(runtime_kind(), before);
    }

    /// The process's runtime kind, read while no read is flipping it.
    fn runtime_kind() -> RuntimeKind {
        let _held = EAGER_READS.lock().unwrap_or_else(PoisonError::into_inner);
        burn_std::runtime_kind()
    }

    /// Prefill and decode times of the real checkpoint, dequantized and as
    /// blocks: `S1_MINI_DIR=<model dir> cargo test --release -- --ignored
    /// --nocapture prefill_and_decode_times`.
    #[cfg(any(
        feature = "cuda",
        feature = "rocm",
        feature = "metal",
        feature = "vulkan"
    ))]
    #[test]
    #[ignore = "needs the real checkpoint and a GPU"]
    fn prefill_and_decode_times() {
        use std::time::Instant;
        let dir = std::path::PathBuf::from(std::env::var("S1_MINI_DIR").unwrap());
        let config: TextConfig =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let gguf = Arc::new(Gguf::open(&dir.join("s1-mini-q4_k_m.gguf")).unwrap());
        let device = crate::qwen3::test_device();
        for blocks in [false, true] {
            let read = Arc::default();
            let mut model = Qwen3::load_as(
                &config,
                &gguf,
                DType::F16,
                &device,
                &read,
                blocks,
                Kernels::Fused,
            )
            .unwrap();
            for len in [40u32, 100, 200, 400] {
                let prompt: Vec<u32> = (0..len).map(|i| 1000 + i * 7).collect();
                // Compiles and tunes everything both timings use.
                model.generate(&prompt, 64, &[], |_| ControlFlow::Continue(()));
                println!("steps: {:?}", model.step_replays());
                let runs = 5;
                let started = Instant::now();
                for _ in 0..runs {
                    model.generate(&prompt, 1, &[], |_| ControlFlow::Continue(()));
                }
                let prefill = started.elapsed() / runs;
                let started = Instant::now();
                for _ in 0..runs {
                    model.generate(&prompt, 64, &[], |_| ControlFlow::Continue(()));
                }
                let total = started.elapsed() / runs;
                println!(
                    "blocks {blocks}: prefill of {len} tokens {prefill:.1?}, decode {:.2?} a token",
                    total.saturating_sub(prefill) / 63
                );
            }
        }
    }

    #[test]
    fn a_checkpoint_loads_and_decodes_in_f16() {
        let mut model = load(DType::F16);
        let tokens = model.generate(PROMPT, 4, &[], |_| ControlFlow::Continue(()));
        assert_eq!(tokens.len(), 4);
    }

    #[test]
    fn a_zeroed_model_decodes_at_the_same_shapes() {
        let config: TextConfig = serde_json::from_value(fixture::config()).unwrap();
        let mut model = Qwen3::zeroed(&config, DType::F32, &crate::qwen3::test_device()).unwrap();
        let tokens = model.generate(PROMPT, 4, &[], |_| ControlFlow::Continue(()));
        assert_eq!(tokens.len(), 4);
    }

    #[test]
    fn windows_and_prefills_come_in_powers_of_two() {
        assert_eq!(window_for(0), MIN_WINDOW);
        assert_eq!(window_for(MIN_WINDOW), 2 * MIN_WINDOW);
        assert_eq!(prefill_len(1), MIN_PREFILL);
        assert_eq!(prefill_len(MIN_PREFILL + 1), 2 * MIN_PREFILL);
    }
}
