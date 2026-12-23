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

use std::collections::HashMap;

use burn::module::{ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::nn::LinearConfig;
use burn::prelude::*;
use burn::tensor::kind::Basic;
use burn::tensor::{DType, Float, TensorData};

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

/// `weight` in `dtype`, what the layer computes in, where it is held narrower:
/// the codec's weights, which its files store in half precision and its decoder
/// computes with in f32 (see [`super::gguf`]). The values are the same, so it
/// computes what it would with the weight held in `dtype`.
pub fn widened<const D: usize>(weight: Tensor<D>, dtype: DType) -> Tensor<D> {
    if weight.dtype() == dtype {
        weight
    } else {
        weight.cast(dtype)
    }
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
            let weight = widened(weight.val(), xs.dtype());
            return burn::tensor::module::linear(xs, weight, self.bias.as_ref().map(Param::val));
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

/// The most bytes one packed buffer holds.
const PACK_BYTES: usize = 32 << 20;

/// Where each tensor starts in a packed buffer: a multiple of this many
/// bytes, which every runtime's buffer offsets accept, so that each is a view
/// of the buffer.
const PACK_ALIGN_BYTES: usize = 4096;

/// `module` with its tensors under [`PACK_BYTES`] moved into a few buffers of
/// up to that size, each tensor a view of one: those of one type together.
///
/// A device allocation's size is rounded up by the driver: CUDA takes every one
/// past 1 MiB in steps of 2 MiB, so one buffer a tensor took 200 MiB more than
/// the 1.7B VoiceDesign model's weights on an RTX 3090. Packed, the rounding is
/// paid once a buffer. Each buffer is filled from the tensors it replaces, which
/// are dropped and handed back to the driver before the next is made, so a load
/// holds one buffer more than its weights at most. The data and the kernels are
/// the same: only where the weights live changes. A tensor past the size
/// keeps its own buffer.
///
/// Call it inside the persistent window the weights were made in: the buffers
/// go to that pool. A load packs its blocks before it makes its dense weights,
/// and those with [`pack_dense`] after, so that the two are never both held
/// unpacked; this one leaves the dense weights as they are, made or not.
pub fn pack_blocks<M: Module>(module: M, device: &Device) -> M {
    let mut found = Tensors::default();
    module.visit(&mut found);
    chunks(found.blocks)
        .into_iter()
        .fold(module, |module, chunk| {
            replace(module, join(chunk, device), HashMap::new(), device)
        })
}

/// [`pack_blocks`] for the dense weights of `module`, all of them made.
pub fn pack_dense<M: Module>(module: M, device: &Device) -> M {
    let mut found = Tensors {
        dense: Some(Vec::new()),
        ..Tensors::default()
    };
    module.visit(&mut found);
    chunks(found.dense.unwrap_or_default())
        .into_iter()
        .fold(module, |module, chunk| {
            replace(module, HashMap::new(), join(chunk, device), device)
        })
}

/// A parameter's tensor, flat, as it lies in memory.
struct Flat<K: Basic> {
    id: ParamId,
    tensor: Tensor<1, K>,
}

/// `tensors` in runs of one type that fit one packed buffer, those too large
/// for one, or whose end no view can have, left out.
fn chunks<K: Basic>(mut tensors: Vec<Flat<K>>) -> Vec<Vec<Flat<K>>> {
    // Stable: those of one type stay in the module's order.
    tensors.sort_by_key(|flat| format!("{:?}", flat.tensor.dtype()));
    let mut chunks: Vec<Vec<Flat<K>>> = Vec::new();
    let mut end = 0usize;
    for flat in tensors {
        let dtype = flat.tensor.dtype();
        let bytes = flat.tensor.dims()[0] * dtype.size();
        // A view's end needs 32-byte alignment.
        if bytes >= PACK_BYTES || !bytes.is_multiple_of(32) {
            continue;
        }
        let start = end.next_multiple_of(PACK_ALIGN_BYTES);
        match chunks.last_mut() {
            Some(chunk) if start + bytes <= PACK_BYTES && chunk[0].tensor.dtype() == dtype => {
                chunk.push(flat);
                end = start + bytes;
            }
            _ => {
                chunks.push(vec![flat]);
                end = bytes;
            }
        }
    }
    chunks
}

/// The tensors of `chunk` copied into one buffer, as views of it.
fn join<K: Basic>(chunk: Vec<Flat<K>>, device: &Device) -> HashMap<ParamId, Tensor<1, K>> {
    let dtype = chunk[0].tensor.dtype();
    let align = PACK_ALIGN_BYTES / dtype.size();
    let mut parts = Vec::with_capacity(2 * chunk.len());
    let mut ranges = Vec::with_capacity(chunk.len());
    let mut end = 0usize;
    let pad = |parts: &mut Vec<_>, end: usize| {
        let start = end.next_multiple_of(align);
        if start > end {
            parts.push(Tensor::empty([start - end], (device, dtype)));
        }
        start
    };
    for Flat { id, tensor } in chunk {
        let start = pad(&mut parts, end);
        let len = tensor.dims()[0];
        ranges.push((id, start, len));
        parts.push(tensor);
        end = start + len;
    }
    pad(&mut parts, end);
    let buffer = Tensor::cat(parts, 0);
    ranges
        .into_iter()
        .map(|(id, start, len)| (id, buffer.clone().narrow(0, start, len)))
        .collect()
}

/// `module` with the parameters named in `blocks` and `dense` replaced by those
/// views, and the tensors they held handed back to the driver.
fn replace<M: Module>(
    module: M,
    blocks: HashMap<ParamId, Tensor<1, Int>>,
    dense: HashMap<ParamId, Tensor<1>>,
    device: &Device,
) -> M {
    let mut views = Views {
        blocks,
        dense,
        inside: Containers::default(),
    };
    let module = module.map(&mut views);
    assert!(
        views.blocks.is_empty() && views.dense.is_empty(),
        "every packed tensor is a parameter"
    );
    // The copies run before the originals are handed back: fusion holds them
    // until then.
    if let Err(e) = device.sync() {
        log::warn!("syncing the device while packing the weights failed: {e:?}");
    }
    device.memory_cleanup();
    module
}

/// The modules a visit is inside of, outermost first, by type.
#[derive(Default)]
struct Containers(Vec<String>);

impl Containers {
    /// `tensor` as it lies in memory, or, given that, as its module holds it: a
    /// linear layer's weight here is column-major ([`super::linear_config`]),
    /// held transposed over its buffer; every other tensor is held as it lies.
    fn stored<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        if D == 2
            && self
                .0
                .last()
                .is_some_and(|c| c == "Struct:Linear" || c == "Struct:QLinear")
        {
            tensor.swap_dims(0, 1)
        } else {
            tensor
        }
    }
}

/// The parameters of a module that [`pack_blocks`] and [`pack_dense`] move, in
/// the order they visit them: the `u32` ones of one dimension, and, when asked
/// for, the floating-point ones, which looking at would make if they weren't.
#[derive(Default)]
struct Tensors {
    blocks: Vec<Flat<Int>>,
    dense: Option<Vec<Flat<Float>>>,
    inside: Containers,
}

impl ModuleVisitor for Tensors {
    fn enter_module(&mut self, _name: &str, container_type: &str) {
        self.inside.0.push(container_type.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.inside.0.pop();
    }

    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<D, Int>>) {
        let tensor = param.val();
        if D == 1 && tensor.dtype() == DType::U32 {
            let len = tensor.dims()[0];
            self.blocks.push(Flat {
                id: param.id,
                tensor: tensor.reshape([len]),
            });
        }
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(dense) = &mut self.dense else {
            return;
        };
        let tensor = param.val();
        // Not a quantized tensor, whose scales lie after its values.
        if matches!(tensor.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            let len: usize = tensor.dims().iter().product();
            dense.push(Flat {
                id: param.id,
                tensor: self.inside.stored(tensor).reshape([len]),
            });
        }
    }
}

/// Replaces each parameter named here with its view.
struct Views {
    blocks: HashMap<ParamId, Tensor<1, Int>>,
    dense: HashMap<ParamId, Tensor<1>>,
    inside: Containers,
}

impl ModuleMapper for Views {
    fn enter_module(&mut self, _name: &str, container_type: &str) {
        self.inside.0.push(container_type.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.inside.0.pop();
    }

    fn map_int<const D: usize>(&mut self, param: Param<Tensor<D, Int>>) -> Param<Tensor<D, Int>> {
        let Some(view) = self.blocks.remove(&param.id) else {
            return param;
        };
        param.map(|tensor| view.reshape(tensor.dims()))
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(view) = self.dense.remove(&param.id) else {
            return param;
        };
        let inside = &self.inside;
        param.map(|tensor| {
            let stored = inside.stored(tensor).dims();
            inside.stored(view.reshape(stored))
        })
    }
}

#[cfg(test)]
mod tests {
    use burn::nn::{Embedding, EmbeddingConfig, Linear};

    use super::*;

    #[derive(Module, Debug)]
    struct Packable {
        blocks: Vec<Param<Tensor<1, Int>>>,
        layers: Vec<Linear>,
        table: Embedding,
        norm: Param<Tensor<1>>,
    }

    fn u32s(tensor: Tensor<1, Int>) -> Vec<u32> {
        let data = tensor.into_data().convert::<u32>();
        data.try_into_vec().unwrap()
    }

    fn f32s<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        let data = tensor.into_data().convert::<f32>();
        data.try_into_vec().unwrap()
    }

    /// Packed, every tensor holds what it held, and a layer computes what it
    /// did: blocks and dense weights, one of a length no view can end at
    /// included, in more than one buffer when they outgrow one.
    #[test]
    fn packed_weights_hold_what_they_held() {
        let device = crate::qwen3::test_device();
        let lens = [8, 2000, 13, PACK_BYTES / 4 - 512, 4096];
        let words = |at: usize, len: usize| -> Vec<u32> {
            (0..len)
                .map(|i| u32::try_from((at * 7919 + i) % 65_521).unwrap())
                .collect()
        };
        let module = Packable {
            blocks: lens
                .iter()
                .enumerate()
                .map(|(at, &len)| {
                    let blocks = TensorData::new(words(at, len), [len]);
                    let blocks = Tensor::from_data(blocks, (&device, DType::U32));
                    Param::initialized(ParamId::new(), blocks)
                })
                .collect(),
            layers: [(24, 40), (7, 16), (128, 3)]
                .into_iter()
                .map(|(d_in, d_out)| crate::qwen3::linear_config(d_in, d_out).init(&device))
                .collect(),
            table: EmbeddingConfig::new(10, 24).init(&device),
            norm: Param::initialized(ParamId::new(), Tensor::ones([48], &device)),
        };
        let table = f32s(module.table.weight.val());
        let input = |layer: &Linear| {
            let [d_in, _] = layer.weight.dims();
            Tensor::<1, Int>::arange(0..i64::try_from(2 * d_in).unwrap(), &device)
                .float()
                .reshape([2, d_in])
        };
        let outputs = |module: &Packable| -> Vec<Vec<f32>> {
            let run = |layer: &Linear| f32s(layer.forward(input(layer)));
            module.layers.iter().map(run).collect()
        };
        let weights = |module: &Packable| -> Vec<Vec<f32>> {
            module.layers.iter().map(|l| f32s(l.weight.val())).collect()
        };
        let (before, computed) = (weights(&module), outputs(&module));
        let packed = pack_dense(pack_blocks(module, &device), &device);
        for (at, (param, &len)) in packed.blocks.iter().zip(&lens).enumerate() {
            assert_eq!(u32s(param.val()), words(at, len), "tensor {at}");
        }
        assert_eq!(weights(&packed), before);
        assert_eq!(f32s(packed.table.weight.val()), table);
        assert_eq!(f32s(packed.norm.val()), vec![1.0; 48]);
        for (got, want) in outputs(&packed)
            .iter()
            .flatten()
            .zip(computed.iter().flatten())
        {
            assert!(
                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "{got} {want}"
            );
        }
    }
}
