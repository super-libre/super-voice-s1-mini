// SPDX-License-Identifier: GPL-3.0-only
//! The GGUF's Q4_K and Q6_K weights kept as blocks on the GPU.
//!
//! Dequantized, S1-mini's weights take 1.5 GB in f16; as blocks they take
//! about a third of that. `burn-kquant` keeps the blocks and computes with
//! them:
//!
//! - one row times a matrix's transpose, the product of every projection
//!   while decoding, reads each block once and unpacks it in registers, so a
//!   decode step reads about a third of the bytes it read in f16;
//! - a prefill unpacks one projection at a time into a scratch matrix that
//!   the tuned matmul then multiplies, so prompts run at the speed they ran
//!   in f16;
//! - the embedding unpacks only the rows of its tokens.
//!
//! This module chooses between those blocks and the dense weights the CPU
//! build keeps: the kernels are written for a GPU.

use burn::module::{Param, ParamId};
use burn::nn::{EmbeddingConfig, LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType, TensorData};
pub use burn_kquant::BlockKind;

use crate::gguf;

/// `bytes`, a whole tensor stored as `kind`, repacked into the words the
/// kernels read (see [`BlockKind`]).
///
/// # Errors
/// If `kind` is not a k-quant this port keeps as blocks.
pub fn repack(kind: gguf::Kind, bytes: &[u8]) -> Result<(BlockKind, Vec<u32>), String> {
    let block_kind = match kind {
        gguf::Kind::Q4K => BlockKind::Q4K,
        gguf::Kind::Q6K => BlockKind::Q6K,
        other => {
            return Err(format!(
                "a {other:?} matrix, where this backend keeps Q4_K and Q6_K as blocks"
            ));
        }
    };
    Ok((block_kind, burn_kquant::repack(block_kind, bytes)))
}

/// Where a model built with blocks gets them: the GGUF, or zeros of the
/// checkpoint's layout for a model that only compiles kernels.
pub trait BlockSource {
    /// The repacked blocks of the GGUF tensor `name`, a `rows × cols` matrix,
    /// as a one-dimensional `u32` tensor.
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> TensorData;
}

/// How a model keeps its projection and embedding weights.
#[derive(Clone, Copy)]
pub enum Weights<'a> {
    /// Dense, in the compute type, filled in afterwards by the store.
    Dense,
    /// As blocks, from the source, while the model is built.
    Blocks(&'a dyn BlockSource),
}

/// A bias-free linear layer whose weight is dense or blocks.
///
/// The dense weight is [`burn::nn::Linear`]'s parameter, named `weight` as there, so a
/// checkpoint's paths are the same for both.
#[derive(Module, Debug)]
pub struct QLinear {
    weight: Option<Param<Tensor<2>>>,
    blocks: Option<Param<Tensor<1, Int>>>,
    d_input: usize,
    d_output: usize,
}

impl QLinear {
    /// The layer `config` describes, its weight the GGUF tensor `name` when
    /// `weights` are blocks.
    pub fn init(config: &LinearConfig, name: &str, weights: Weights<'_>, device: &Device) -> Self {
        assert!(!config.bias, "the projections here have no bias");
        let (weight, blocks) = match weights {
            Weights::Dense => (Some(config.init(device).weight), None),
            Weights::Blocks(source) => {
                let data = source.blocks(name, config.d_output, config.d_input);
                let blocks = Tensor::<1, Int>::from_data(data, (device, DType::U32));
                (None, Some(Param::initialized(ParamId::new(), blocks)))
            }
        };
        Self {
            weight,
            blocks,
            d_input: config.d_input,
            d_output: config.d_output,
        }
    }

    /// `xs` (…, `d_input`) times the weight's transpose: (…, `d_output`).
    pub fn forward<const D: usize>(&self, xs: Tensor<D>) -> Tensor<D> {
        let Some(blocks) = &self.blocks else {
            let weight = self.weight.as_ref().expect("a dense layer has its weight");
            return burn::tensor::module::linear(xs, weight.val(), None);
        };
        let dims = xs.dims();
        let rows: usize = dims[..D - 1].iter().product();
        let xs = xs.reshape([rows, self.d_input]);
        let out = if rows == 1 {
            burn_kquant::matvec(xs, blocks.val(), self.d_output)
        } else {
            // A prefill: the whole matrix, unpacked into a scratch the matmul
            // reads column-major, as it reads a dense weight on a GPU.
            let dtype = xs.dtype();
            let weight =
                burn_kquant::dequantize_all(blocks.val(), self.d_output, self.d_input, dtype);
            xs.matmul(weight.transpose())
        };
        let mut shape = dims;
        shape[D - 1] = self.d_output;
        out.reshape(shape)
    }
}

impl QLinear {
    /// A layer with no weight at all, standing in for one whose blocks a [`QFused`] holds.
    pub fn absent(d_input: usize, d_output: usize) -> Self {
        Self {
            weight: None,
            blocks: None,
            d_input,
            d_output,
        }
    }

    /// Whether the weight is blocks.
    pub fn is_blocks(&self) -> bool {
        self.blocks.is_some()
    }

    /// `silu(gate) * up` times the weight's transpose, given `gate_up` (1, 1, 2 · `d_input`),
    /// the gate then the up projection, in one kernel: `None` unless the weight is blocks.
    pub fn forward_gated(&self, gate_up: Tensor<3>) -> Option<Tensor<3>> {
        let blocks = self.blocks.as_ref()?;
        let [b, l, width] = gate_up.dims();
        if b * l != 1 || width != 2 * self.d_input {
            return None;
        }
        let out =
            burn_kquant::matvec_gated(gate_up.reshape([1, width]), blocks.val(), self.d_output);
        Some(out.reshape([1, 1, self.d_output]))
    }
}

/// Bias-free projections of one input whose weights are blocks of one kind, kept as one matrix,
/// their rows one after the other: a decode step runs one matvec for all of them, and each
/// output row is computed exactly as its own layer computes it. A prefill unpacks and multiplies
/// each projection on its own, as [`QLinear`] does.
#[derive(Module, Debug)]
pub struct QFused {
    blocks: Param<Tensor<1, Int>>,
    d_input: usize,
    /// The output width of each projection, in order.
    parts: Vec<usize>,
}

impl QFused {
    /// The GGUF tensors `names`, `parts[i]` × `d_input` each, as one matrix: `None` if they are
    /// not all blocks of one kind.
    pub fn init(
        names: &[String],
        d_input: usize,
        parts: &[usize],
        source: &dyn BlockSource,
        device: &Device,
    ) -> Option<Self> {
        let mut words = Vec::new();
        let mut per_row = None;
        for (name, &rows) in names.iter().zip(parts) {
            let part: Vec<u32> = source.blocks(name, rows, d_input).try_into_vec().ok()?;
            let row = part.len() / rows;
            if *per_row.get_or_insert(row) != row {
                return None;
            }
            words.extend(part);
        }
        let len = words.len();
        let blocks =
            Tensor::<1, Int>::from_data(TensorData::new(words, [len]), (device, DType::U32));
        Some(Self {
            blocks: Param::initialized(ParamId::new(), blocks),
            d_input,
            parts: parts.to_vec(),
        })
    }

    /// All the projections of `xs` (1, 1, `d_input`), side by side: (1, 1, Σ `parts`). `None`
    /// for more than one row.
    pub fn forward_row(&self, xs: Tensor<3>) -> Option<Tensor<3>> {
        let [b, l, _] = xs.dims();
        if b * l != 1 {
            return None;
        }
        let total: usize = self.parts.iter().sum();
        Some(
            burn_kquant::matvec(xs.reshape([1, self.d_input]), self.blocks.val(), total)
                .reshape([1, 1, total]),
        )
    }

    /// Each projection of `xs` (…, `d_input`): (…, `parts[i]`).
    pub fn forward<const D: usize>(&self, xs: Tensor<D>) -> Vec<Tensor<D>> {
        let dims = xs.dims();
        let rows: usize = dims[..D - 1].iter().product();
        let xs = xs.reshape([rows, self.d_input]);
        let total: usize = self.parts.iter().sum();
        let shape = |width: usize| {
            let mut shape = dims;
            shape[D - 1] = width;
            shape
        };
        if rows == 1 {
            let out = self
                .forward_row(xs.reshape([1, 1, self.d_input]))
                .expect("one row")
                .reshape([1, total]);
            let mut start = 0;
            return self
                .parts
                .iter()
                .map(|&width| {
                    let part = out.clone().narrow(1, start, width).reshape(shape(width));
                    start += width;
                    part
                })
                .collect();
        }
        let blocks = &self.blocks;
        let words_per_row = blocks.val().dims()[0] / total;
        let dtype = xs.dtype();
        let mut start = 0;
        self.parts
            .iter()
            .map(|&width| {
                let blocks = blocks
                    .val()
                    .narrow(0, start * words_per_row, width * words_per_row);
                start += width;
                let weight = burn_kquant::dequantize_all(blocks, width, self.d_input, dtype);
                xs.clone().matmul(weight.transpose()).reshape(shape(width))
            })
            .collect()
    }
}

/// A token embedding whose table is dense or blocks.
#[derive(Module, Debug)]
pub struct QEmbedding {
    weight: Option<Param<Tensor<2>>>,
    blocks: Option<Param<Tensor<1, Int>>>,
    vocab: usize,
    hidden: usize,
    /// What a table of blocks unpacks its rows into.
    #[module(skip)]
    dtype: DType,
}

impl QEmbedding {
    /// A table of `vocab` rows of `hidden`, the GGUF tensor `name` unpacked
    /// into `dtype` when `weights` are blocks.
    pub fn init(
        vocab: usize,
        hidden: usize,
        name: &str,
        weights: Weights<'_>,
        dtype: DType,
        device: &Device,
    ) -> Self {
        let (weight, blocks) = match weights {
            Weights::Dense => (
                Some(EmbeddingConfig::new(vocab, hidden).init(device).weight),
                None,
            ),
            Weights::Blocks(source) => {
                let data = source.blocks(name, vocab, hidden);
                let blocks = Tensor::<1, Int>::from_data(data, (device, DType::U32));
                (None, Some(Param::initialized(ParamId::new(), blocks)))
            }
        };
        Self {
            weight,
            blocks,
            vocab,
            hidden,
            dtype,
        }
    }

    /// The rows of `ids` (B, L): (B, L, hidden).
    pub fn forward(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let Some(blocks) = &self.blocks else {
            let weight = self.weight.as_ref().expect("a dense table has its weight");
            return burn::tensor::module::embedding(weight.val(), ids);
        };
        let [b, l] = ids.dims();
        burn_kquant::dequantize_rows(
            blocks.val(),
            ids.reshape([b * l]),
            self.vocab,
            self.hidden,
            self.dtype,
        )
        .reshape([b, l, self.hidden])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::QK_K;
    use crate::gguf::tests::{Rng, q4k_bytes, q6k_bytes};

    /// `burn-kquant` unpacks the GGUF's blocks as this backend's reader does,
    /// so the GPU build computes with the weights the CPU build dequantizes.
    #[test]
    fn burn_kquant_dequantizes_as_the_reader_does() {
        let mut rng = Rng(0x005e_ed0f_b10c);
        let q4k: Vec<u8> = (0..6)
            .flat_map(|_| {
                let scales = std::array::from_fn(|_| rng.byte() & 63);
                let mins = std::array::from_fn(|_| rng.byte() & 63);
                let quants: Vec<u8> = (0..QK_K).map(|_| rng.byte() & 0xF).collect();
                let (d, dmin) = (
                    f32::from(rng.byte()) / 4096.0,
                    f32::from(rng.byte()) / 8192.0,
                );
                q4k_bytes(d, dmin, scales, mins, &quants)
            })
            .collect();
        let q6k: Vec<u8> = (0..6)
            .flat_map(|_| {
                let scales = std::array::from_fn(|_| rng.byte().cast_signed());
                let quants: Vec<u8> = (0..QK_K).map(|_| rng.byte() & 63).collect();
                q6k_bytes(f32::from(rng.byte()) / 65536.0, scales, &quants)
            })
            .collect();
        for (kind, bytes) in [(gguf::Kind::Q4K, q4k), (gguf::Kind::Q6K, q6k)] {
            let mut want = vec![0f32; 6 * QK_K];
            gguf::dequantize(kind, &bytes, &mut want);
            let (block_kind, words) = repack(kind, &bytes).unwrap();
            assert_eq!(words.len(), 6 * block_kind.words());
            assert_eq!(
                burn_kquant::dequantize(block_kind, &bytes),
                want,
                "{kind:?}"
            );
        }
        assert!(repack(gguf::Kind::F16, &[0; 4]).is_err());
    }
}
