//! The talker's and the code predictor's projections kept as Q4_K and Q6_K blocks on the GPU.
//!
//! The checkpoints ship bf16 weights, and a frame reads all of them: one decode step of the
//! talker and fifteen passes of the code predictor, every projection a single row times its
//! matrix. In f16 that is about 5 GB a frame for the 1.7B models. `burn-kquant` keeps the
//! blocks and computes with them instead:
//!
//! - one row times a matrix's transpose reads each block once and unpacks it in registers, so a
//!   step reads about a third of the bytes it read in f16;
//! - a prefill unpacks one projection at a time into a scratch matrix that the tuned matmul then
//!   multiplies, so prompts run at the speed they ran in f16.
//!
//! The blocks are made as the weights are read ([`super::quantization`]): `burn-kquant`'s
//! quantizer is llama.cpp's reference one, so the blocks are the ones `llama-quantize` would
//! write. This module holds the layers that choose between them and the dense weights a CPU
//! build, or `QWEN_TTS_WEIGHTS=dense`, keeps.

use burn::module::{Param, ParamId};
use burn::nn::LinearConfig;
use burn::prelude::*;
use burn::tensor::{DType, TensorData};

/// Up to this many rows, a product with blocks is a matvec a row: the first pass of the code
/// predictor has two, and unpacking every matrix it reads to multiply two rows would write and
/// read the dense weights a frame, the bytes the blocks are there to save.
const MATVEC_ROWS: usize = 4;

/// `xs` (rows, k) times the transpose of the `n × k` matrix `blocks` hold, a row at a time.
fn matvec_rows(xs: Tensor<2>, blocks: &Tensor<1, Int>, n: usize) -> Tensor<2> {
    let [rows, k] = xs.dims();
    if rows == 1 {
        return burn_kquant::matvec(xs, blocks.clone(), n);
    }
    let out = (0..rows)
        .map(|row| {
            burn_kquant::matvec(
                xs.clone().narrow(0, row, 1).reshape([1, k]),
                blocks.clone(),
                n,
            )
        })
        .collect();
    Tensor::cat(out, 0)
}

/// Where a model built with blocks gets them.
pub trait BlockSource: Sync {
    /// The repacked blocks of the checkpoint's tensor `name`, a `rows × cols` matrix, as a
    /// one-dimensional `u32` tensor: `None` where that tensor stays dense.
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<TensorData>;
}

/// How a model keeps its projection weights.
#[derive(Clone, Copy)]
pub enum Weights<'a> {
    /// Dense, in the compute type, filled in afterwards by the store.
    Dense,
    /// As blocks where the source has them, while the model is built; dense elsewhere.
    Blocks(&'a dyn BlockSource),
}

impl Weights<'_> {
    /// The blocks of `name`, a `rows × cols` matrix, on `device`, where there are any.
    fn blocks(
        self,
        name: &str,
        rows: usize,
        cols: usize,
        device: &Device,
    ) -> Option<Param<Tensor<1, Int>>> {
        let Weights::Blocks(source) = self else {
            return None;
        };
        let data = source.blocks(name, rows, cols)?;
        let blocks = Tensor::<1, Int>::from_data(data, (device, DType::U32));
        Some(Param::initialized(ParamId::new(), blocks))
    }
}

/// A linear layer whose weight is dense or blocks.
///
/// The dense weight and bias are [`burn::nn::Linear`]'s parameters, named as there, so a
/// checkpoint's paths are the same for both. Blocks have no bias: no projection the blocks
/// serve has one.
#[derive(Module, Debug)]
pub struct QLinear {
    weight: Option<Param<Tensor<2>>>,
    bias: Option<Param<Tensor<1>>>,
    blocks: Option<Param<Tensor<1, Int>>>,
    d_input: usize,
    d_output: usize,
}

impl QLinear {
    /// The layer `config` describes, its weight the checkpoint's tensor `name` as blocks where
    /// `weights` has them.
    pub fn init(config: &LinearConfig, name: &str, weights: Weights<'_>, device: &Device) -> Self {
        let blocks = if config.bias {
            None
        } else {
            weights.blocks(name, config.d_output, config.d_input, device)
        };
        let (weight, bias) = match blocks {
            Some(_) => (None, None),
            None => {
                let linear = config.init(device);
                (Some(linear.weight), linear.bias)
            }
        };
        Self {
            weight,
            bias,
            blocks,
            d_input: config.d_input,
            d_output: config.d_output,
        }
    }

    /// A layer with no weight at all, standing in for one whose blocks a [`QFused`] holds.
    pub fn absent(d_input: usize, d_output: usize) -> Self {
        Self {
            weight: None,
            bias: None,
            blocks: None,
            d_input,
            d_output,
        }
    }

    /// Whether the weight is blocks.
    pub fn is_blocks(&self) -> bool {
        self.blocks.is_some()
    }

    /// `xs` (…, `d_input`) times the weight's transpose, plus the bias: (…, `d_output`).
    pub fn forward<const D: usize>(&self, xs: Tensor<D>) -> Tensor<D> {
        let Some(blocks) = &self.blocks else {
            let weight = self.weight.as_ref().expect("a dense layer has its weight");
            return burn::tensor::module::linear(
                xs,
                weight.val(),
                self.bias.as_ref().map(Param::val),
            );
        };
        let dims = xs.dims();
        let rows: usize = dims[..D - 1].iter().product();
        let xs = xs.reshape([rows, self.d_input]);
        let out = if rows <= MATVEC_ROWS {
            matvec_rows(xs, &blocks.val(), self.d_output)
        } else {
            // A prefill: the whole matrix, unpacked into a scratch the matmul reads column-major,
            // as it reads a dense weight on a GPU.
            let dtype = xs.dtype();
            let weight =
                burn_kquant::dequantize_all(blocks.val(), self.d_output, self.d_input, dtype);
            xs.matmul(weight.transpose())
        };
        let mut shape = dims;
        shape[D - 1] = self.d_output;
        out.reshape(shape)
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
    /// The checkpoint's tensors `names`, `parts[i]` × `d_input` each, as one matrix: `None`
    /// unless `weights` has them all as blocks of one kind.
    pub fn init(
        names: &[String],
        d_input: usize,
        parts: &[usize],
        weights: Weights<'_>,
        device: &Device,
    ) -> Option<Self> {
        let Weights::Blocks(source) = weights else {
            return None;
        };
        let mut words = Vec::new();
        let mut per_row = None;
        for (name, &rows) in names.iter().zip(parts) {
            let part: Vec<u32> = source.blocks(name, rows, d_input)?.try_into_vec().ok()?;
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
        if rows <= MATVEC_ROWS {
            let out = matvec_rows(xs, &self.blocks.val(), total);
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
        let words_per_row = self.blocks.val().dims()[0] / total;
        let dtype = xs.dtype();
        let mut start = 0;
        self.parts
            .iter()
            .map(|&width| {
                let blocks =
                    self.blocks
                        .val()
                        .narrow(0, start * words_per_row, width * words_per_row);
                start += width;
                let weight = burn_kquant::dequantize_all(blocks, width, self.d_input, dtype);
                xs.clone().matmul(weight.transpose()).reshape(shape(width))
            })
            .collect()
    }
}
