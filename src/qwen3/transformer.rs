//! Decoder-only transformer shared by the Qwen3-TTS talker, its code predictor and the
//! speech-tokenizer decoder. The speech-tokenizer encoder borrows its attention layer, see
//! [`Attention`].
//!
//! The three stacks are all Qwen3-style (pre-norm, SwiGLU MLP, RoPE, grouped-query attention)
//! and only differ in a few knobs captured by [`TransformerConfig`]: whether queries/keys get a
//! per-head RMS normalization, whether the residual branches carry a learnt layer scale and
//! whether attention is restricted to a sliding window.
//!
//! The talker uses multimodal RoPE (`mrope`) in the reference implementation. Text-to-speech only
//! ever feeds it text/codec tokens, so the three position streams are identical and the result is
//! exactly the standard 1D rotary embedding implemented here.
//!
//! The parameters live in [`Transformer`], everything that changes while generating (the rotary
//! tables and the key/value caches) lives in [`TransformerState`], so a stack can be shared
//! while each generation keeps its own cache.
//!
//! The talker decodes one token a step over a fixed cache, in a step that is captured as a
//! graph and replayed. Burn writes nothing in place while it captures, so the step only reads
//! the cache: it returns its keys and values, and the host stores them after each replay (see
//! [`Transformer::forward_step`] and [`TransformerState::store`]).
//!
//! The two stacks that normalize their queries and keys, the talker and the code predictor, run
//! the kernels `burn-kquant` and cubek offer for them on a GPU (see [`Kernels`]): the norm and the
//! rotation of the heads in one launch (`burn_kquant::norm_rope`), the hidden norms in one
//! launch each (`burn_kquant::rms_norm`), the attention of a code predictor pass of one token
//! over its cache in cubek's split-keys kernel, and, where the weights are blocks, the query and
//! key projections as one matvec and the gate and up ones as another, with the `SiLU` and
//! product in the down projection's. The codec's stacks keep the operations they ran before.

use burn::module::Param;
use burn::nn::{RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::module::{AttentionCache, attention};
use burn::tensor::ops::{AttentionModuleOptions, CausalAlignment};
use burn::tensor::{DType, IndexingUpdateOp, IntDType};

use crate::qwen3::Kernels;
use crate::qwen3::config::Activation;
use crate::qwen3::kquant::{QFused, QLinear, Weights};

#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    pub hidden_act: Activation,
    pub attention_bias: bool,
    /// Qwen3 per-head RMS normalization of the queries and keys.
    pub qk_norm: bool,
    /// Learnt per-channel scaling of the residual branches.
    pub layer_scale: bool,
    /// Restrict every query to the `sliding_window` most recent keys (itself included).
    pub sliding_window: Option<usize>,
}

/// Precomputed rotary tables, `(max_position_embeddings, head_dim)`.
///
/// The rotation pairs channel `i` with `i + D / 2`, the convention of the reference
/// implementation: `out = x * cos + rotate_half(x) * sin` where `rotate_half` swaps the two
/// halves and negates the first. The tables are stored full width, with the sign of the rotated
/// half folded into `sin`, so that the rotation is one gather along the channels followed by
/// arithmetic the fusion folds into the surrounding kernels. Narrowing the halves and
/// concatenating them back costs six kernels per tensor instead.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor<2>,
    sin: Tensor<2>,
    /// The channel each output channel is rotated with: `i + D / 2` for the first half, `i - D / 2`
    /// for the second.
    rotate: Tensor<1, Int>,
}

/// The rotary tables of the stacks that normalize their queries and keys, which
/// `burn_kquant::norm_rope` rotates with in the launch that normalizes them: half width,
/// `(max_position_embeddings, head_dim / 2)`, the cosine and the sine of each pair's angle, and
/// every position, `0..max_position_embeddings`, for a pass to narrow to its own without an
/// upload.
#[derive(Debug, Clone)]
pub struct HalfRotary {
    cos: Tensor<2>,
    sin: Tensor<2>,
    positions: Tensor<1, Int>,
}

impl HalfRotary {
    /// The same angles as [`RotaryEmbedding::new`]: inverse frequencies in f64, angles in f32.
    pub fn new(dim: usize, theta: f64, max_seq_len: usize, dtype: DType, device: &Device) -> Self {
        let half = dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1f32 / theta.powf(2. * i as f64 / dim as f64) as f32)
            .collect();
        let mut cos = Vec::with_capacity(max_seq_len * half);
        let mut sin = Vec::with_capacity(max_seq_len * half);
        for pos in 0..max_seq_len {
            let angles = inv_freq.iter().map(|freq| pos as f32 * freq);
            cos.extend(angles.clone().map(f32::cos));
            sin.extend(angles.map(f32::sin));
        }
        let shape = [max_seq_len, half];
        Self {
            cos: Tensor::<2>::from_data(TensorData::new(cos, shape), device).cast(dtype),
            sin: Tensor::<2>::from_data(TensorData::new(sin, shape), device).cast(dtype),
            positions: Tensor::arange(0..max_seq_len as i64, device),
        }
    }

    /// The rotation of the `seq_len` positions from `offset`.
    fn slice(&self, offset: usize, seq_len: usize) -> RotarySlice {
        self.at(self.positions.clone().narrow(0, offset, seq_len))
    }

    /// The rotation of the positions `positions` (L) holds, read on the device.
    fn at(&self, positions: Tensor<1, Int>) -> RotarySlice {
        RotarySlice::Half {
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            positions: positions.unsqueeze(),
        }
    }
}

impl RotaryEmbedding {
    pub fn new(dim: usize, theta: f64, max_seq_len: usize, dtype: DType, device: &Device) -> Self {
        let half = dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1f32 / theta.powf(2. * i as f64 / dim as f64) as f32)
            .collect();
        let mut cos = Vec::with_capacity(max_seq_len * dim);
        let mut sin = Vec::with_capacity(max_seq_len * dim);
        for pos in 0..max_seq_len {
            let angles: Vec<f32> = inv_freq.iter().map(|freq| pos as f32 * freq).collect();
            // Both halves see the same angle; the first half subtracts its rotated partner.
            cos.extend(angles.iter().map(|theta| theta.cos()));
            cos.extend(angles.iter().map(|theta| theta.cos()));
            sin.extend(angles.iter().map(|theta| -theta.sin()));
            sin.extend(angles.iter().map(|theta| theta.sin()));
        }
        let rotate: Vec<i64> = (half..dim).chain(0..half).map(|i| i as i64).collect();
        let shape = [max_seq_len, dim];
        Self {
            cos: Tensor::<2>::from_data(TensorData::new(cos, shape), device).cast(dtype),
            sin: Tensor::<2>::from_data(TensorData::new(sin, shape), device).cast(dtype),
            rotate: Tensor::<1, Int>::from_data(TensorData::new(rotate, [dim]), device),
        }
    }

    /// The rows of the tables for `seq_len` positions starting at `offset`, broadcastable over
    /// (B, H, L, D). Sliced once per forward and shared by every layer.
    fn slice(&self, offset: usize, seq_len: usize) -> RotarySlice {
        let dim = self.cos.dims()[1];
        RotarySlice::Full {
            cos: self
                .cos
                .clone()
                .narrow(0, offset, seq_len)
                .reshape([1, 1, seq_len, dim]),
            sin: self
                .sin
                .clone()
                .narrow(0, offset, seq_len)
                .reshape([1, 1, seq_len, dim]),
            rotate: self.rotate.clone(),
        }
    }

    /// The rows of the tables for the single position held by `pos`, looked up on the device
    /// so that the pass does not depend on the position's value.
    fn gather(&self, pos: &Tensor<1, Int>) -> RotarySlice {
        let dim = self.cos.dims()[1];
        RotarySlice::Full {
            cos: self
                .cos
                .clone()
                .select(0, pos.clone())
                .reshape([1, 1, 1, dim]),
            sin: self
                .sin
                .clone()
                .select(0, pos.clone())
                .reshape([1, 1, 1, dim]),
            rotate: self.rotate.clone(),
        }
    }
}

/// The rotary tables narrowed to the positions of one forward pass.
#[derive(Debug, Clone)]
pub enum RotarySlice {
    /// Full-width rows, applied by [`Self::apply`].
    Full {
        cos: Tensor<4>,
        sin: Tensor<4>,
        rotate: Tensor<1, Int>,
    },
    /// The half-width tables and the positions, (1, L), applied after the norm of each head,
    /// see [`HalfRotary`].
    Half {
        cos: Tensor<2>,
        sin: Tensor<2>,
        positions: Tensor<2, Int>,
    },
}

impl RotarySlice {
    /// Applies RoPE to `xs` (B, H, L, D).
    fn apply(&self, xs: Tensor<4>) -> Tensor<4> {
        let Self::Full { cos, sin, rotate } = self else {
            panic!("half-width tables rotate a normalized head, see `apply_normed`")
        };
        let rotated = xs.clone().select(3, rotate.clone());
        xs * cos.clone() + rotated * sin.clone()
    }

    /// Applies an RMS norm by `weight`, (D) or (H, D), to every head of `xs` (B, H, L, D), then
    /// RoPE: one kernel with fused `kernels` on a GPU, `burn_kquant::rms_norm` then
    /// `rotary_encoding` with composed ones.
    fn apply_normed<const W: usize>(
        &self,
        xs: Tensor<4>,
        weight: Tensor<W>,
        epsilon: f64,
        kernels: Kernels,
    ) -> Tensor<4> {
        let Self::Half {
            cos,
            sin,
            positions,
        } = self
        else {
            panic!("a normalized head rotates by the half-width tables")
        };
        if kernels.composed() {
            use burn::tensor::module::{RotaryPairing, rotary_encoding};
            let [_, heads, _, d] = xs.dims();
            let normed = match weight.dims()[..] {
                [_] => burn_kquant::rms_norm(xs, weight.reshape([d]), epsilon),
                _ => {
                    let ones = Tensor::<1>::ones([d], &xs.device()).cast(xs.dtype());
                    burn_kquant::rms_norm(xs, ones, epsilon) * weight.reshape([1, heads, 1, d])
                }
            };
            return rotary_encoding(
                normed,
                cos.clone(),
                sin.clone(),
                positions.clone(),
                RotaryPairing::Halves,
            );
        }
        burn_kquant::norm_rope(
            xs,
            weight,
            epsilon,
            cos.clone(),
            sin.clone(),
            positions.clone(),
        )
    }
}

/// Keys and values of a single attention layer, grown one call at a time by concatenation, for
/// sequences of any length.
#[derive(Debug, Clone)]
pub struct KvCache(Option<(Tensor<4>, Tensor<4>)>);

impl KvCache {
    /// Stores the keys and values `k` and `v` (B, Hkv, L, D) of the tokens that follow the
    /// cached ones and returns everything cached so far, (B, Hkv, cached + L, D).
    fn append(&mut self, k: Tensor<4>, v: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let (k, v) = match self.0.take() {
            Some((prev_k, prev_v)) => (
                Tensor::cat(vec![prev_k, k], 2),
                Tensor::cat(vec![prev_v, v], 2),
            ),
            None => (k, v),
        };
        self.0 = Some((k.clone(), v.clone()));
        (k, v)
    }
}

/// The keys and values of every attention layer of a stack in one buffer,
/// (2 × layers, Hkv, capacity, D): layer `i`'s keys at `2i`, its values at `2i + 1`.
///
/// Preallocated to a fixed capacity, so that a decode step's shapes do not change with its
/// position, and written only in place, so that the buffer never moves under the captured
/// steps that read it. A captured step writes nothing: Burn writes nothing in place while it
/// captures, so a step that stored its keys and values would store them in a buffer of its own,
/// and every replay would read the cache as it was at the capture. The step returns them
/// instead (see [`Transformer::forward_step`]), and the host stores them after each replay with
/// [`TransformerState::store`], one write outside the graph that lands in place.
#[derive(Debug, Clone)]
pub(crate) struct FixedCache {
    kv: Tensor<4>,
}

impl FixedCache {
    /// The first `len` positions of layer `layer`'s keys and values, (1, Hkv, len, D) each.
    fn layer(&self, layer: usize, len: usize) -> (Tensor<4>, Tensor<4>) {
        let at = |row| self.kv.clone().narrow(0, row, 1).narrow(2, 0, len);
        (at(2 * layer), at(2 * layer + 1))
    }

    /// Stores the keys and values `new` (2 × layers, Hkv, L, D) of the tokens at positions
    /// `pos..pos + L`, every layer in one write.
    fn write(&mut self, new: Tensor<4>, pos: usize) {
        let [rows, h, capacity, d] = self.kv.dims();
        let len = new.dims()[2];
        assert!(
            pos + len <= capacity,
            "a cache of {capacity} positions cannot hold positions {pos}..{}",
            pos + len
        );
        warn_if_shared(&self.kv);
        self.kv
            .inplace(|cache| cache.slice_assign([0..rows, 0..h, pos..pos + len, 0..d], new));
    }

    /// Stores the keys and values `new` (2 × layers, Hkv, 1, D) a decode step returned at the
    /// position `pos` (1) holds.
    fn store(&mut self, new: Tensor<4>, pos: Tensor<1, Int>) {
        warn_if_shared(&self.kv);
        self.kv
            .inplace(|cache| cache.select_assign(2, pos, new, IndexingUpdateOp::Assign));
    }

    /// Moves the cache to a buffer of `capacity` positions, keeping its content.
    fn grow(&mut self, capacity: usize) {
        let [rows, h, old, d] = self.kv.dims();
        assert!(
            capacity >= old,
            "a cache cannot shrink from {old} to {capacity} positions"
        );
        let mut grown = cache_buffer([rows, h, capacity, d], self.kv.dtype(), &self.kv.device());
        let old_kv = self.kv.clone();
        grown.inplace(|cache| cache.slice_assign([0..rows, 0..h, 0..old, 0..d], old_kv));
        self.kv = grown;
    }
}

/// A cache buffer of `shape`, zeros, in the persistent pool.
///
/// The cache is among the largest buffers the model allocates past its weights, 56 MiB at 512
/// positions and 224 at 2048. In the dynamic pools it would set the size of every page they
/// carve from then on, those of the prefill's and the steps' temporaries included: a few
/// megabytes of those would hold a page the cache's size. The persistent pool fits it exactly,
/// and a cleanup hands it back once nothing holds it.
fn cache_buffer(shape: [usize; 4], dtype: DType, device: &Device) -> Tensor<4> {
    device.memory_persistent_allocations((), |()| Tensor::zeros(shape, (device, dtype)))
}

/// Warns when the cache buffer is shared as it is written: the write then lands in a copy,
/// which moves the cache, and a captured step goes on reading the old buffer.
fn warn_if_shared(cache: &Tensor<4>) {
    if !cache.can_mut() {
        log::warn!(
            "the key/value cache is shared when written: the write moves it, and a captured \
             step would read the old one"
        );
    }
}

/// Where a forward pass of several tokens, or of one at a known position, keeps its keys and
/// values.
pub(crate) enum LayerCache<'a> {
    /// A layer's own growing cache.
    Growing(&'a mut KvCache),
    /// Layer `layer`'s rows of the stack's fixed cache, which the pass reads before its
    /// position, and `new`, where the pass leaves the keys and values of its tokens for
    /// [`Transformer::forward`] to write into the cache once every layer has run. No layer
    /// writes the cache while the views of the layers before it may still be queued: that
    /// write would land in a copy and move the cache, see [`warn_if_shared`].
    Fixed {
        cache: &'a FixedCache,
        layer: usize,
        new: &'a mut Vec<Tensor<4>>,
    },
}

/// Where a forward pass puts its tokens in the cache: at `offset..offset + L`, decided when the
/// pass is built. A single token also has `length`, `offset + 1` as a `u32` on the device,
/// what cubek's attention over a cache reads, when its state holds the lengths.
#[derive(Clone, Copy)]
pub(crate) struct Step<'a> {
    pub(crate) offset: usize,
    pub(crate) length: Option<&'a Tensor<1, Int>>,
}

/// What the rotary tables of a stack are made from.
#[derive(Debug, Clone, Copy)]
struct Rope {
    /// Whether the stack normalizes its queries and keys, and so takes [`HalfRotary`].
    half: bool,
    dim: usize,
    theta: f64,
}

impl Rope {
    /// The tables of the first `positions` positions, in the persistent pool: they live as
    /// long as the state does, and in the dynamic pools would keep a page from the driver.
    fn tables(
        self,
        positions: usize,
        dtype: DType,
        device: &Device,
    ) -> (Option<RotaryEmbedding>, Option<HalfRotary>) {
        let Self { half, dim, theta } = self;
        device.memory_persistent_allocations((), |()| {
            if half {
                let half = HalfRotary::new(dim, theta, positions, dtype, device);
                (None, Some(half))
            } else {
                let full = RotaryEmbedding::new(dim, theta, positions, dtype, device);
                (Some(full), None)
            }
        })
    }
}

/// Everything a [`Transformer`] needs on top of its parameters to run a generation.
#[derive(Debug, Clone)]
pub struct TransformerState {
    rope: Rope,
    /// The full-width tables of a stack that does not normalize its queries and keys, the
    /// half-width ones of a stack that does.
    rotary_emb: Option<RotaryEmbedding>,
    half_rotary: Option<HalfRotary>,
    /// One growing cache per layer, unless the state has a fixed one.
    caches: Vec<KvCache>,
    fixed: Option<FixedCache>,
    /// `0..capacity`, for a state with positions: what a token's position is compared with to
    /// mask the positions after it.
    positions: Option<Tensor<1, Int>>,
    /// `1..=capacity` as `u32`, for a state with positions: the length a single token at a
    /// position attends, see [`Step`].
    lengths: Option<Tensor<1, Int>>,
    /// Whether the passes over this state are captured, see [`Self::for_capture`].
    captured: bool,
    /// What the residual stream is carried at, see [`Self::with_residual_scale`].
    residual_scale: f32,
    sliding_window: Option<usize>,
    dtype: DType,
    device: Device,
}

impl TransformerState {
    pub fn new(cfg: &TransformerConfig, dtype: DType, device: &Device) -> Self {
        Self::reaching(cfg, cfg.max_position_embeddings, dtype, device)
    }

    /// [`new`](Self::new), for passes over the first `positions` only: the rotary tables hold
    /// no more than those.
    fn reaching(cfg: &TransformerConfig, positions: usize, dtype: DType, device: &Device) -> Self {
        let rope = Rope {
            half: cfg.qk_norm,
            dim: cfg.head_dim,
            theta: cfg.rope_theta,
        };
        let (rotary_emb, half_rotary) = rope.tables(positions, dtype, device);
        Self {
            rope,
            rotary_emb,
            half_rotary,
            caches: vec![KvCache(None); cfg.num_hidden_layers],
            fixed: None,
            positions: None,
            lengths: None,
            captured: false,
            residual_scale: 1.,
            sliding_window: cfg.sliding_window,
            dtype,
            device: device.clone(),
        }
    }

    /// Like [`new`](Self::new), for sequences of at most `capacity` tokens, with their
    /// positions on the device: a pass of one token then attends through cubek's kernel over a
    /// cache, and a captured pass of several masks causally with them, see
    /// [`Self::for_capture`].
    pub fn with_positions(
        cfg: &TransformerConfig,
        capacity: usize,
        dtype: DType,
        device: &Device,
    ) -> Self {
        let mut state = Self::reaching(cfg, capacity, dtype, device);
        state.positions = Some(Tensor::arange(0..capacity as i64, device));
        state.lengths = Some(lengths(capacity, device));
        state
    }

    /// Like [`new`](Self::new), with one cache for one sequence of at most `capacity` positions,
    /// preallocated and written in place, see [`FixedCache`].
    pub fn new_fixed(
        cfg: &TransformerConfig,
        capacity: usize,
        dtype: DType,
        device: &Device,
    ) -> Self {
        let mut state = Self::with_positions(cfg, capacity, dtype, device);
        let shape = [
            2 * cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            capacity,
            cfg.head_dim,
        ];
        state.caches = Vec::new();
        state.fixed = Some(FixedCache {
            kv: cache_buffer(shape, dtype, device),
        });
        state
    }

    /// Marks a state with positions as one whose passes of several tokens are captured, which
    /// makes them mask causally without the upload a capture on wgpu cannot hold, see
    /// [`Self::attention_bias`].
    pub fn for_capture(mut self) -> Self {
        assert!(
            self.positions.is_some(),
            "only a state with positions is captured"
        );
        self.captured = true;
        self
    }

    /// Stores the keys and values `new` (2 × layers, Hkv, 1, D) that
    /// [`Transformer::forward_step`] returned for the token at the position `pos` (1) holds, in
    /// place.
    pub fn store(&mut self, new: Tensor<4>, pos: Tensor<1, Int>) {
        self.fixed
            .as_mut()
            .expect("only a fixed cache is stored to")
            .store(new, pos);
    }

    /// Carries the residual stream of the passes over this state at `scale` times its value,
    /// to keep it within the range of the dtype. RMS normalization, its epsilon scaled alike
    /// (see [`norm_scaled`]), is blind to the scale, so every layer sees the input it would
    /// unscaled, and its attention and MLP outputs, which have no bias, are scaled to match:
    /// the MLP's before the product of its gate and up projections, the largest value a layer
    /// holds. The final normalization undoes it.
    pub fn with_residual_scale(mut self, scale: f32) -> Self {
        self.residual_scale = scale;
        self
    }

    /// `xs` at the scale the residual stream is carried at.
    fn scale_residual(&self, xs: Tensor<3>) -> Tensor<3> {
        if self.residual_scale == 1. {
            xs
        } else {
            xs.mul_scalar(self.residual_scale)
        }
    }

    /// The number of positions of the fixed cache.
    pub fn capacity(&self) -> usize {
        assert!(self.fixed.is_some(), "only a fixed cache has a capacity");
        self.positions
            .as_ref()
            .expect("a fixed cache has positions")
            .dims()[0]
    }

    /// Moves the fixed cache to a buffer of `capacity` positions, keeping its content.
    pub fn grow(&mut self, capacity: usize) {
        self.fixed
            .as_mut()
            .expect("only a fixed cache grows")
            .grow(capacity);
        self.positions = Some(Tensor::arange(0..capacity as i64, &self.device));
        self.lengths = Some(lengths(capacity, &self.device));
        (self.rotary_emb, self.half_rotary) = self.rope.tables(capacity, self.dtype, &self.device);
    }

    /// The rotation of the `seq_len` positions from `offset`.
    fn rotary(&self, offset: usize, seq_len: usize) -> RotarySlice {
        match (&self.half_rotary, &self.rotary_emb) {
            (Some(half), _) => half.slice(offset, seq_len),
            (None, Some(full)) => full.slice(offset, seq_len),
            (None, None) => unreachable!("a state has one kind of rotary tables"),
        }
    }

    /// The rotation of the single position `pos` holds, read on the device.
    fn rotary_at(&self, pos: &Tensor<1, Int>) -> RotarySlice {
        match (&self.half_rotary, &self.rotary_emb) {
            (Some(half), _) => half.at(pos.clone()),
            (None, Some(full)) => full.gather(pos),
            (None, None) => unreachable!("a state has one kind of rotary tables"),
        }
    }

    /// `offset + 1` as a `u32` on the device, for a single token over a fixed cache.
    fn length_at(&self, offset: usize) -> Option<Tensor<1, Int>> {
        Some(self.lengths.as_ref()?.clone().narrow(0, offset, 1))
    }

    /// Additive attention mask (1, 1, 1, capacity) for one query at the position held by `pos`
    /// attending to a fixed cache: `-1e9` from the query's own position on, which the cache
    /// does not hold yet (see [`Transformer::forward_step`]).
    fn mask(&self, pos: &Tensor<1, Int>) -> Tensor<4> {
        let positions = self
            .positions
            .as_ref()
            .expect("only a fixed cache is attended through a mask");
        let capacity = positions.dims()[0];
        (positions.clone() - pos.clone())
            .greater_equal_elem(0)
            .float()
            .mul_scalar(-1e9)
            .reshape([1, 1, 1, capacity])
    }

    /// Forgets the cached keys and values, to start a new sequence at offset 0. A fixed cache
    /// keeps them: the next sequence overwrites them from position 0, and a step masks the
    /// positions after its own.
    pub fn reset(&mut self) {
        for cache in self.caches.iter_mut() {
            cache.0 = None;
        }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// What a forward pass over `seq_len` tokens starting at `offset` takes from the state: the
    /// attention bias, the rotary rows of its positions and the per-layer caches.
    pub(crate) fn step(
        &mut self,
        seq_len: usize,
        offset: usize,
    ) -> (Option<Tensor<4>>, RotarySlice, &mut [KvCache]) {
        let bias = self.attention_bias(seq_len, offset);
        let rotary = self.rotary(offset, seq_len);
        (bias, rotary, self.caches.as_mut_slice())
    }

    /// Additive attention bias of shape (1, 1, seq_len, offset + seq_len) in the state's
    /// dtype: 0 on the keys a query may attend to, `-inf` on the others.
    ///
    /// A bias rather than a boolean mask: on ROCm, Burn's attention with a boolean mask is
    /// wrong whatever the mask holds — 0.3 to 3.9 off with every key open, on an AMD BC-250
    /// (gfx1013) — where a bias, and the causal flag, match softmax(q kᵀ/√d) v to 1e-6.
    ///
    /// The reference implementation lets a query attend to the keys `j` such that
    /// `i - j < w`, i.e. the window covers `w` keys including the query itself.
    ///
    /// Without a sliding window the causal flag of the attention op is all that is needed,
    /// except in a captured pass, see [`Self::for_capture`]. Where the attention op runs its
    /// fallback, as it does on wgpu, the flag has it build the mask out of two `arange`s
    /// uploaded from the host, and a wgpu capture records dispatches only: the upload fails
    /// the capture. A fixed cache holds its positions on the device already, so the bias is
    /// built from them there instead. A single query needs none, which keeps it on
    /// [`Attention::decode`].
    fn attention_bias(&self, seq_len: usize, offset: usize) -> Option<Tensor<4>> {
        let Some(window) = self.sliding_window else {
            if !self.captured || seq_len == 1 {
                return None;
            }
            let positions = self.positions.as_ref()?;
            let kv_len = offset + seq_len;
            let queries = positions
                .clone()
                .narrow(0, offset, seq_len)
                .reshape([seq_len, 1])
                .expand([seq_len, kv_len]);
            let keys = positions
                .clone()
                .narrow(0, 0, kv_len)
                .reshape([1, kv_len])
                .expand([seq_len, kv_len]);
            // `-1e9` rather than `-inf`, as in [`Self::mask`], so that the open keys' product
            // stays 0. The cast takes it to `-inf` in f16, whose range it exceeds.
            return Some(
                keys.greater(queries)
                    .float()
                    .mul_scalar(-1e9)
                    .cast(self.dtype)
                    .reshape([1, 1, seq_len, kv_len]),
            );
        };
        let window = window.saturating_sub(1);
        let kv_len = offset + seq_len;
        let bias: Vec<f32> = (0..seq_len)
            .flat_map(|i| {
                (0..kv_len).map(move |j| {
                    let causal = j <= i + offset;
                    // Within the window iff `(i + offset) - j <= w`, rearranged to
                    // `j + w >= i + offset` to stay in `usize`.
                    let in_window = j + window >= i + offset;
                    if causal && in_window {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        Some(
            Tensor::<4>::from_data(TensorData::new(bias, [1, 1, seq_len, kv_len]), &self.device)
                .cast(self.dtype),
        )
    }
}

/// `1..=capacity` as `u32`: the cached length each position attends, itself included.
fn lengths(capacity: usize, device: &Device) -> Tensor<1, Int> {
    Tensor::<1, Int>::arange(1..capacity as i64 + 1, device).cast(IntDType::U32)
}

#[derive(Module, Debug)]
struct Mlp {
    gate_proj: QLinear,
    up_proj: QLinear,
    /// The gate and up projections as one matrix, when their weights are blocks of one kind;
    /// `gate_proj` and `up_proj` are then [`QLinear::absent`].
    gate_up: Option<QFused>,
    down_proj: QLinear,
    #[module(skip)]
    act_fn: Activation,
}

impl Mlp {
    fn init(
        cfg: &TransformerConfig,
        name: &str,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        let linear = |d_in, d_out, tensor: &str| {
            let config = crate::qwen3::linear_config(d_in, d_out).with_bias(false);
            QLinear::init(&config, &format!("{name}.{tensor}.weight"), weights, device)
        };
        let (hidden, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let gate_up = fuse(
            weights,
            kernels,
            name,
            &["gate_proj", "up_proj"],
            hidden,
            &[inter, inter],
            device,
        );
        let (gate_proj, up_proj) = if gate_up.is_some() {
            (
                QLinear::absent(hidden, inter),
                QLinear::absent(hidden, inter),
            )
        } else {
            (
                linear(hidden, inter, "gate_proj"),
                linear(hidden, inter, "up_proj"),
            )
        };
        Self {
            gate_proj,
            up_proj,
            gate_up,
            down_proj: linear(inter, hidden, "down_proj"),
            act_fn: cfg.hidden_act,
        }
    }

    /// The MLP of `xs`, times `scale`, see [`TransformerState::with_residual_scale`].
    fn forward(&self, xs: Tensor<3>, scale: f32) -> Tensor<3> {
        // A decode step on blocks: the gate and up projections in one matvec, and the SiLU and
        // product in the down projection's, which reads them side by side. Not at a scale: the
        // product is what the scale keeps within f16, and the kernel forms it unscaled.
        if scale == 1.
            && self.act_fn == Activation::Silu
            && self.down_proj.is_blocks()
            && let Some(fused) = &self.gate_up
            && let Some(gate_up) = fused.forward_row(xs.clone())
        {
            return self
                .down_proj
                .forward_gated(gate_up)
                .expect("a row, and blocks");
        }
        let (gate, up) = match &self.gate_up {
            Some(fused) => {
                let mut parts = fused.forward(xs).into_iter();
                (parts.next().expect("a gate"), parts.next().expect("an up"))
            }
            None => (self.gate_proj.forward(xs.clone()), self.up_proj.forward(xs)),
        };
        let lhs = self.act_fn.forward(gate);
        let lhs = if scale == 1. {
            lhs
        } else {
            lhs.mul_scalar(scale)
        };
        self.down_proj.forward(lhs * up)
    }
}

/// The projections `tensors` of `name`, `parts[i]` × `d_input` each, as one [`QFused`] matrix:
/// when the weights are blocks, all of one kind, and `kernels` are the fused ones.
fn fuse(
    weights: Weights<'_>,
    kernels: Kernels,
    name: &str,
    tensors: &[&str],
    d_input: usize,
    parts: &[usize],
    device: &Device,
) -> Option<QFused> {
    if kernels.composed() {
        return None;
    }
    let names: Vec<String> = tensors
        .iter()
        .map(|t| format!("{name}.{t}.weight"))
        .collect();
    QFused::init(&names, d_input, parts, weights, device)
}

/// `norm` of `xs`, a residual stream carried at `scale` times its value: what it gives the
/// unscaled stream. That takes its epsilon scaled alike, by `scale²`, since RMS normalization is
/// blind to the scale of its input only where the epsilon is negligible, and small inputs, such
/// as the code predictor's embeddings, are not; otherwise Burn's `RmsNorm::forward`.
fn norm_scaled(norm: &RmsNorm, xs: Tensor<3>, scale: f32) -> Tensor<3> {
    if scale == 1. {
        return norm.forward(xs);
    }
    let dtype = xs.dtype();
    let epsilon = norm.epsilon * f64::from(scale).powi(2);
    let rms = (xs.clone().cast(DType::F32).square().mean_dim(2) + epsilon).sqrt();
    (xs / rms.cast(dtype)) * norm.gamma.val().unsqueeze()
}

/// [`norm_scaled`] with `kernels`: with fused ones, `burn_kquant::rms_norm`, one launch of
/// cubek's tuned kernel on a GPU, its epsilon scaled as `norm_scaled` scales it.
fn norm_with(norm: &RmsNorm, xs: Tensor<3>, scale: f32, kernels: Kernels) -> Tensor<3> {
    if kernels.composed() {
        return norm_scaled(norm, xs, scale);
    }
    let epsilon = norm.epsilon * f64::from(scale).powi(2);
    burn_kquant::rms_norm(xs, norm.gamma.val(), epsilon)
}

/// The fused kernel's options for causal attention, aligned on the bottom right corner. Leaving
/// `scale` unset keeps the default `1/sqrt(head_dim)` and the flash-attention path.
fn causal() -> AttentionModuleOptions {
    AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal: true,
        causal_alignment: CausalAlignment::BottomRight,
        sliding_window: None,
    }
}

/// Repeats each key/value head `n_rep` times, the grouped-query attention expansion.
fn repeat_kv(xs: Tensor<4>, n_rep: usize) -> Tensor<4> {
    if n_rep == 1 {
        return xs;
    }
    let [b, h, l, d] = xs.dims();
    xs.unsqueeze_dim::<5>(2)
        .expand([b, h, n_rep, l, d])
        .reshape([b, h * n_rep, l, d])
}

#[derive(Module, Debug)]
pub(crate) struct Attention {
    q_proj: QLinear,
    k_proj: QLinear,
    /// The query and key projections as one matrix, when their weights are blocks of one kind;
    /// `q_proj` and `k_proj` are then [`QLinear::absent`].
    qk: Option<QFused>,
    v_proj: QLinear,
    o_proj: QLinear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    /// The query norm's weight once a query head, then the key norm's once a key head,
    /// (H + Hkv, D): the weight a row of `qk`, turned as one set of heads, is normalized by.
    /// Built from the norms by [`Self::pack_norms`].
    #[module(skip)]
    qk_norm: Option<Tensor<2>>,
    #[module(skip)]
    kernels: Kernels,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
}

impl Attention {
    /// A dense attention layer running fused kernels: what the codec's encoder borrows.
    pub(crate) fn init(cfg: &TransformerConfig, device: &Device) -> Self {
        Self::init_with(cfg, "", Weights::Dense, Kernels::Fused, device)
    }

    /// The attention layer `cfg` describes, whose projections are the checkpoint's tensors
    /// under `name`, kept as `weights` says.
    pub(crate) fn init_with(
        cfg: &TransformerConfig,
        name: &str,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        let head_dim = cfg.head_dim;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let linear = |d_in, d_out, tensor: &str| {
            let config = crate::qwen3::linear_config(d_in, d_out).with_bias(cfg.attention_bias);
            QLinear::init(&config, &format!("{name}.{tensor}.weight"), weights, device)
        };
        let norm = || {
            cfg.qk_norm.then(|| {
                RmsNormConfig::new(head_dim)
                    .with_epsilon(cfg.rms_norm_eps)
                    .init(device)
            })
        };
        let (hidden, q_out, kv_out) = (
            cfg.hidden_size,
            num_heads * head_dim,
            num_kv_heads * head_dim,
        );
        let qk = if cfg.attention_bias || !cfg.qk_norm {
            None
        } else {
            fuse(
                weights,
                kernels,
                name,
                &["q_proj", "k_proj"],
                hidden,
                &[q_out, kv_out],
                device,
            )
        };
        let (q_proj, k_proj) = if qk.is_some() {
            (
                QLinear::absent(hidden, q_out),
                QLinear::absent(hidden, kv_out),
            )
        } else {
            (
                linear(hidden, q_out, "q_proj"),
                linear(hidden, kv_out, "k_proj"),
            )
        };
        Self {
            q_proj,
            k_proj,
            qk,
            v_proj: linear(hidden, kv_out, "v_proj"),
            o_proj: linear(q_out, hidden, "o_proj"),
            q_norm: norm(),
            k_norm: norm(),
            qk_norm: None,
            kernels,
            num_heads,
            num_kv_heads,
            num_kv_groups: num_heads / num_kv_heads,
            head_dim,
        }
    }

    /// Packs the query and key norms' weights for a fused projection's row, once they hold the
    /// checkpoint's.
    fn pack_norms(&mut self) {
        let (Some(_), Some(q_norm), Some(k_norm)) = (&self.qk, &self.q_norm, &self.k_norm) else {
            return;
        };
        let heads = |norm: &RmsNorm, heads: usize| {
            norm.gamma
                .val()
                .unsqueeze_dim::<2>(0)
                .expand([heads, self.head_dim])
        };
        self.qk_norm = Some(Tensor::cat(
            vec![
                heads(q_norm, self.num_heads),
                heads(k_norm, self.num_kv_heads),
            ],
            0,
        ));
    }

    /// The queries (B, H, L, D) and the keys and values (B, Hkv, L, D) of `xs` (B, L, hidden),
    /// normalized where the stack normalizes them, and rotated.
    fn project(&self, xs: Tensor<3>, rotary: &RotarySlice) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let [b, l, _] = xs.dims();
        // (B, L, H * D) -> (B, H, L, D)
        let split =
            |xs: Tensor<3>, heads: usize| xs.reshape([b, l, heads, self.head_dim]).swap_dims(1, 2);
        let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) else {
            let q = split(self.q_proj.forward(xs.clone()), self.num_heads);
            let k = split(self.k_proj.forward(xs.clone()), self.num_kv_heads);
            let v = split(self.v_proj.forward(xs), self.num_kv_heads);
            return (rotary.apply(q), rotary.apply(k), v);
        };
        // Qwen3 normalizes every head of the queries and keys, over their last dimension,
        // before the rotation: `norm_rope` does both, one kernel on a GPU. One token's queries
        // and keys from the fused projection are one row: viewed as H + Hkv heads, each by its
        // own norm's weight (both norms share the config's epsilon), they take one launch.
        if let (Some(fused), Some(weight)) = (&self.qk, &self.qk_norm)
            && let Some(row) = fused.forward_row(xs.clone())
        {
            let v = split(self.v_proj.forward(xs), self.num_kv_heads);
            let heads = self.num_heads + self.num_kv_heads;
            let qk = rotary.apply_normed(
                split(row, heads),
                weight.clone(),
                q_norm.epsilon,
                self.kernels,
            );
            let q = qk.clone().narrow(1, 0, self.num_heads);
            let k = qk.narrow(1, self.num_heads, self.num_kv_heads);
            return (q, k, v);
        }
        let (q, k) = match &self.qk {
            Some(fused) => {
                let mut parts = fused.forward(xs.clone()).into_iter();
                (parts.next().expect("a query"), parts.next().expect("a key"))
            }
            None => (
                self.q_proj.forward(xs.clone()),
                self.k_proj.forward(xs.clone()),
            ),
        };
        let v = split(self.v_proj.forward(xs), self.num_kv_heads);
        let q = rotary.apply_normed(
            split(q, self.num_heads),
            q_norm.gamma.val(),
            q_norm.epsilon,
            self.kernels,
        );
        let k = rotary.apply_normed(
            split(k, self.num_kv_heads),
            k_norm.gamma.val(),
            k_norm.epsilon,
            self.kernels,
        );
        (q, k, v)
    }

    /// Attention of the tokens `xs` (B, L, hidden) at positions `step.offset..offset + L`, which
    /// stores their keys and values in `cache`.
    pub(crate) fn forward(
        &self,
        xs: Tensor<3>,
        bias: Option<&Tensor<4>>,
        rotary: &RotarySlice,
        cache: LayerCache<'_>,
        step: Step<'_>,
    ) -> Tensor<3> {
        let [b, l, _] = xs.dims();
        let (q, k, v) = self.project(xs, rotary);
        let (k, v) = match cache {
            LayerCache::Growing(cache) => cache.append(k, v),
            LayerCache::Fixed { cache, layer, new } => {
                new.push(k.clone());
                new.push(v.clone());
                if step.offset == 0 {
                    (k, v)
                } else {
                    let (cached_k, cached_v) = cache.layer(layer, step.offset);
                    (
                        Tensor::cat(vec![cached_k, k], 2),
                        Tensor::cat(vec![cached_v, v], 2),
                    )
                }
            }
        };

        let out = match step.length {
            Some(length) if l == 1 && bias.is_none() && !self.kernels.composed() => {
                let len = k.dims()[2];
                self.cached(q, k, v, length, len)
            }
            _ if l == 1 && bias.is_none() => self.decode(q, k, v),
            _ => {
                let k = repeat_kv(k, self.num_kv_groups);
                let v = repeat_kv(v, self.num_kv_groups);

                // One fused kernel rather than a matmul/softmax/matmul chain. Leaving `scale`
                // unset keeps the default `1/sqrt(head_dim)` and the flash-attention path; the
                // causal flag aligns on the bottom right corner, which is what a query attending
                // to a whole key/value cache needs. A bias takes the matmul/softmax/matmul chain
                // instead, as the flash kernels have no input for one.
                let options = AttentionModuleOptions {
                    is_causal: bias.is_none(),
                    ..causal()
                };
                attention(q, k, v, None, bias.cloned(), None, options)
                    .swap_dims(1, 2)
                    .reshape([b, l, self.num_heads * self.head_dim])
            }
        };
        self.o_proj.forward(out)
    }

    /// Attention of a single query (B, H, 1, D) over the first `length` (a `u32` on the
    /// device) of the cached keys and values (B, Hkv, depth, D), itself included: cubek's
    /// split-keys kernel, one launch where [`Self::decode`] takes half a dozen.
    fn cached(
        &self,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        length: &Tensor<1, Int>,
        depth: usize,
    ) -> Tensor<3> {
        let [b, _, l, _] = q.dims();
        let cache = AttentionCache::new(length.clone(), depth);
        attention(q, k, v, None, None, Some(cache), causal())
            .swap_dims(1, 2)
            .reshape([b, l, self.num_heads * self.head_dim])
    }

    /// Attention of one token `xs` (1, 1, hidden) over layer `layer`'s fixed cache, which
    /// `mask` (1, 1, 1, capacity) hides from the token's own position on, and over the token
    /// itself.
    ///
    /// Reads the cache and writes nothing: the token's keys and values come back with the
    /// output, (2, Hkv, 1, D), for the caller to store, see [`FixedCache`].
    fn forward_step(
        &self,
        xs: Tensor<3>,
        rotary: &RotarySlice,
        cache: &FixedCache,
        layer: usize,
        mask: &Tensor<4>,
    ) -> (Tensor<3>, Tensor<4>) {
        let (q, k, v) = self.project(xs, rotary);
        let capacity = mask.dims()[3];
        let (cached_k, cached_v) = cache.layer(layer, capacity);
        let out = self.decode_step(q, cached_k, cached_v, mask, k.clone(), v.clone());
        (self.o_proj.forward(out), Tensor::cat(vec![k, v], 0))
    }

    /// The query heads (B, H, 1, D) grouped by the key/value head they share,
    /// (B, Hkv, G, D), so that `(B, Hkv, G, D) @ (B, Hkv, D, L)` scores every head at once and
    /// the result comes out in the head order.
    ///
    /// The attention op has no kernel for one query and falls back to a dozen small ones on top
    /// of the copies expanding the keys and values to every head; the grouping turns that
    /// expansion into a reshape.
    fn group(&self, q: Tensor<4>) -> Tensor<4> {
        let [b, _, _, _] = q.dims();
        q.reshape([b, self.num_kv_heads, self.num_kv_groups, self.head_dim])
    }

    /// The scores of the grouped queries `q` against the keys `k` (B, Hkv, L, D), scaled, in
    /// f32 as the attention kernels compute the softmax.
    fn scores(&self, q: Tensor<4>, k: Tensor<4>) -> Tensor<4> {
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        q.matmul(k.transpose()).mul_scalar(scale).cast(DType::F32)
    }

    /// Attention of a single query (B, H, 1, D) over the cached keys and values (B, Hkv, L, D),
    /// all of which a last query attends to, so no mask is needed.
    fn decode(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<3> {
        let [b, _, _, _] = q.dims();
        let dtype = q.dtype();
        let q = self.group(q);
        let probs = burn::tensor::activation::softmax(self.scores(q, k), 3).cast(dtype);
        probs
            .matmul(v)
            .reshape([b, 1, self.num_heads * self.head_dim])
    }

    /// Attention of a single query (B, H, 1, D) over the cached keys and values
    /// (B, Hkv, W, D), masked by `mask` (1, 1, 1, W), and over the query's own key and value
    /// (B, Hkv, 1, D).
    ///
    /// The same as [`Self::decode`] over the cache with the token's key and value stored at its
    /// position, without storing them: its score joins the cached ones as one more column
    /// before the softmax, and its value joins the weighted sum after the matmul. Only the
    /// scores are copied, never the cache.
    fn decode_step(
        &self,
        q: Tensor<4>,
        cached_k: Tensor<4>,
        cached_v: Tensor<4>,
        mask: &Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
    ) -> Tensor<3> {
        let [b, _, _, _] = q.dims();
        let window = cached_k.dims()[2];
        let dtype = q.dtype();
        let q = self.group(q);
        let cached = self.scores(q.clone(), cached_k) + mask.clone();
        let own = self.scores(q, k);
        let probs =
            burn::tensor::activation::softmax(Tensor::cat(vec![cached, own], 3), 3).cast(dtype);
        let out =
            probs.clone().narrow(3, 0, window).matmul(cached_v) + probs.narrow(3, window, 1) * v;
        out.reshape([b, 1, self.num_heads * self.head_dim])
    }
}

/// Learnt per-channel scaling of a residual branch.
#[derive(Module, Debug)]
pub(crate) struct LayerScale {
    scale: Param<Tensor<1>>,
}

impl LayerScale {
    pub(crate) fn init(size: usize, device: &Device) -> Self {
        Self {
            scale: Param::from_tensor(Tensor::ones([size], device)),
        }
    }

    pub(crate) fn forward(&self, xs: Tensor<3>) -> Tensor<3> {
        xs * self.scale.val().unsqueeze()
    }
}

#[derive(Module, Debug)]
struct DecoderLayer {
    self_attn: Attention,
    mlp: Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    self_attn_layer_scale: Option<LayerScale>,
    mlp_layer_scale: Option<LayerScale>,
    #[module(skip)]
    kernels: Kernels,
}

impl DecoderLayer {
    fn init(
        cfg: &TransformerConfig,
        name: &str,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        let norm = || {
            RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device)
        };
        let layer_scale = || {
            cfg.layer_scale
                .then(|| LayerScale::init(cfg.hidden_size, device))
        };
        Self {
            self_attn: Attention::init_with(
                cfg,
                &format!("{name}.self_attn"),
                weights,
                kernels,
                device,
            ),
            mlp: Mlp::init(cfg, &format!("{name}.mlp"), weights, kernels, device),
            input_layernorm: norm(),
            post_attention_layernorm: norm(),
            self_attn_layer_scale: layer_scale(),
            mlp_layer_scale: layer_scale(),
            kernels,
        }
    }

    fn forward(
        &self,
        xs: Tensor<3>,
        bias: Option<&Tensor<4>>,
        rotary: &RotarySlice,
        cache: LayerCache<'_>,
        step: Step<'_>,
        scale: f32,
    ) -> Tensor<3> {
        self.around(xs, scale, |xs| {
            self.self_attn.forward(xs, bias, rotary, cache, step)
        })
    }

    /// [`Self::forward`] for one token that reads layer `layer`'s rows of the fixed `cache`
    /// and returns its keys and values, (2, Hkv, 1, D), instead of storing them. See
    /// [`Attention::forward_step`].
    fn forward_step(
        &self,
        xs: Tensor<3>,
        rotary: &RotarySlice,
        (cache, layer): (&FixedCache, usize),
        mask: &Tensor<4>,
        scale: f32,
    ) -> (Tensor<3>, Tensor<4>) {
        let mut kv = None;
        let xs = self.around(xs, scale, |xs| {
            let (out, new) = self.self_attn.forward_step(xs, rotary, cache, layer, mask);
            kv = Some(new);
            out
        });
        (xs, kv.expect("the attention ran"))
    }

    /// The layer on `xs` given what its attention makes of them, `attend`, with the residual
    /// stream carried at `scale`.
    fn around(
        &self,
        xs: Tensor<3>,
        scale: f32,
        attend: impl FnOnce(Tensor<3>) -> Tensor<3>,
    ) -> Tensor<3> {
        let residual = xs.clone();
        let hidden = attend(norm_with(&self.input_layernorm, xs, scale, self.kernels));
        let hidden = match &self.self_attn_layer_scale {
            Some(layer_scale) => layer_scale.forward(hidden),
            None => hidden,
        };
        let hidden = if scale == 1. {
            hidden
        } else {
            hidden.mul_scalar(scale)
        };
        let xs = residual + hidden;

        let hidden = self.mlp.forward(
            norm_with(
                &self.post_attention_layernorm,
                xs.clone(),
                scale,
                self.kernels,
            ),
            scale,
        );
        let hidden = match &self.mlp_layer_scale {
            Some(layer_scale) => layer_scale.forward(hidden),
            None => hidden,
        };
        xs + hidden
    }
}

/// A stack of decoder layers followed by the final RMS normalization.
///
/// The stack works on input embeddings rather than token ids: the various Qwen3-TTS front-ends
/// sum text, codec and speaker embeddings before feeding it.
#[derive(Module, Debug)]
pub struct Transformer {
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    #[module(skip)]
    kernels: Kernels,
}

impl Transformer {
    /// A dense stack running the composed operations it always ran: the codec's.
    pub fn init(cfg: &TransformerConfig, device: &Device) -> Self {
        Self::init_with(cfg, "", Weights::Dense, Kernels::Fused, device)
    }

    /// The stack `cfg` describes, whose layers are the checkpoint's tensors under
    /// `name.layers.{i}`, its projections kept as `weights` says.
    pub fn init_with(
        cfg: &TransformerConfig,
        name: &str,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        Self {
            layers: (0..cfg.num_hidden_layers)
                .map(|i| {
                    DecoderLayer::init(cfg, &format!("{name}.layers.{i}"), weights, kernels, device)
                })
                .collect(),
            norm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            kernels,
        }
    }

    /// The first `layers` layers and the final norm, over the same weights.
    pub fn first_layers(&self, layers: usize) -> Self {
        Self {
            layers: self.layers.iter().take(layers).cloned().collect(),
            ..self.clone()
        }
    }

    /// Readies the weights for the fused kernels, once they hold the checkpoint's: packs each
    /// layer's query and key norms for its fused query and key projection.
    pub fn pack_norms(&mut self) {
        for layer in &mut self.layers {
            layer.self_attn.pack_norms();
        }
    }

    /// Runs the stack on `xs` (B, L, hidden) whose first token sits at position `offset` and
    /// returns the normalized hidden states (B, L, hidden). Keys and values are appended to the
    /// per-layer caches of `state`, so consecutive calls must use increasing offsets.
    pub fn forward(&self, xs: Tensor<3>, offset: usize, state: &mut TransformerState) -> Tensor<3> {
        let [_b, seq_len, _] = xs.dims();
        let bias = state.attention_bias(seq_len, offset);
        let rotary = state.rotary(offset, seq_len);
        let length = if seq_len == 1 {
            state.length_at(offset)
        } else {
            None
        };
        let mut xs = state.scale_residual(xs);
        let scale = state.residual_scale;
        let step = Step {
            offset,
            length: length.as_ref(),
        };
        let mut new = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let cache = match &state.fixed {
                Some(cache) => LayerCache::Fixed {
                    cache,
                    layer: i,
                    new: &mut new,
                },
                None => LayerCache::Growing(&mut state.caches[i]),
            };
            xs = layer.forward(xs, bias.as_ref(), &rotary, cache, step, scale);
        }
        if let Some(cache) = &mut state.fixed {
            cache.write(Tensor::cat(new, 0), offset);
        }
        norm_with(&self.norm, xs, scale, self.kernels)
    }

    /// Runs the stack on one token `xs` (1, 1, hidden) at the position held by `pos`, which is
    /// not read on the host: the pass is the same for every position, so it can be captured
    /// once and replayed. Needs the fixed cache of [`TransformerState::new_fixed`]; the token
    /// attends to the cache up to its own position and to itself.
    ///
    /// Returns the normalized hidden state (1, 1, hidden) and the token's keys and values for
    /// every layer, (2 × layers, Hkv, 1, D), which the pass does not store: it only reads the
    /// cache, so that a captured pass reads the cache the host keeps writing rather than its
    /// own copy of it. Give them to [`TransformerState::store`] before the next position's
    /// pass.
    pub fn forward_step(
        &self,
        xs: Tensor<3>,
        pos: &Tensor<1, Int>,
        state: &TransformerState,
    ) -> (Tensor<3>, Tensor<4>) {
        let cache = state
            .fixed
            .as_ref()
            .expect("a step at a position held by a tensor needs a fixed cache");
        let rotary = state.rotary_at(pos);
        let mask = state.mask(pos);
        let mut xs = state.scale_residual(xs);
        let scale = state.residual_scale;
        let mut kv = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let (out, new) = layer.forward_step(xs, &rotary, (cache, i), &mask, scale);
            xs = out;
            kv.push(new);
        }
        (
            norm_with(&self.norm, xs, scale, self.kernels),
            Tensor::cat(kv, 0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    fn tiny_config(sliding_window: Option<usize>) -> TransformerConfig {
        TransformerConfig {
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.,
            max_position_embeddings: 16,
            hidden_act: Activation::Silu,
            attention_bias: false,
            qk_norm: true,
            layer_scale: false,
            sliding_window,
        }
    }

    fn values(bias: Tensor<4>) -> Vec<f32> {
        bias.into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()
    }

    /// A decode step at the position `at` holds, its keys and values then stored as the talker
    /// stores them.
    fn step_at(
        stack: &Transformer,
        xs: Tensor<3>,
        at: &Tensor<1, Int>,
        state: &mut TransformerState,
    ) -> Tensor<3> {
        let (out, kv) = stack.forward_step(xs, at, state);
        state.store(kv, at.clone());
        out
    }

    fn max_abs_diff(a: Tensor<3>, b: Tensor<3>) -> f32 {
        (a - b).abs().max().into_scalar::<f32>()
    }

    /// A prompt then steps at positions held on the device, each step's keys and values stored
    /// after it, give what one pass over the whole sequence gives, a fixed cache grown
    /// mid-sequence included.
    #[test]
    fn decode_steps_match_one_pass_over_the_sequence() {
        let device = crate::qwen3::test_device();
        let cfg = tiny_config(None);
        let stack = Transformer::init(&cfg, &device);
        let xs = Tensor::<3>::random([1, 10, cfg.hidden_size], Distribution::Default, &device);
        let mut whole = TransformerState::new(&cfg, DType::F32, &device);
        let expected = stack.forward(xs.clone(), 0, &mut whole);

        for (capacity, grow_at) in [(16, None), (4, Some(4))] {
            let mut state = TransformerState::new_fixed(&cfg, capacity, DType::F32, &device);
            let mut outputs = vec![stack.forward(xs.clone().narrow(1, 0, 3), 0, &mut state)];
            for pos in 3..10 {
                if Some(pos) == grow_at {
                    state.grow(16);
                }
                let at = Tensor::<1, Int>::from_data([pos as i64], &device);
                outputs.push(step_at(
                    &stack,
                    xs.clone().narrow(1, pos, 1),
                    &at,
                    &mut state,
                ));
            }
            let diff = max_abs_diff(expected.clone(), Tensor::cat(outputs, 1));
            assert!(
                diff < 1e-4,
                "capacity {capacity}: the steps differ by {diff}"
            );
        }
    }

    /// A step reads the cache and writes nothing: run twice at one position, it gives the same
    /// output and keys and values both times, and a stale entry left past its position, by an
    /// earlier and longer sequence, does not reach it.
    #[test]
    fn a_step_writes_nothing_and_ignores_what_lies_past_it() {
        let device = crate::qwen3::test_device();
        let cfg = tiny_config(None);
        let stack = Transformer::init(&cfg, &device);
        let long = Tensor::<3>::random([1, 8, cfg.hidden_size], Distribution::Default, &device);
        let short = Tensor::<3>::random([1, 3, cfg.hidden_size], Distribution::Default, &device);
        let next = Tensor::<3>::random([1, 1, cfg.hidden_size], Distribution::Default, &device);
        let at = Tensor::<1, Int>::from_data([3i64], &device);

        let mut clean = TransformerState::new_fixed(&cfg, 8, DType::F32, &device);
        let _ = stack.forward(short.clone(), 0, &mut clean);
        let (expected, expected_kv) = stack.forward_step(next.clone(), &at, &clean);

        let mut stale = TransformerState::new_fixed(&cfg, 8, DType::F32, &device);
        let _ = stack.forward(long, 0, &mut stale);
        let _ = stack.forward(short, 0, &mut stale);
        for _ in 0..2 {
            let (out, kv) = stack.forward_step(next.clone(), &at, &stale);
            assert!(max_abs_diff(expected.clone(), out) < 1e-6);
            let kv_diff = (expected_kv.clone() - kv).abs().max().into_scalar::<f32>();
            assert!(kv_diff < 1e-6, "{kv_diff}");
        }
    }

    /// A query at position `i + offset` sees the keys up to itself, and within a window of
    /// `w` only the `w` most recent of them.
    #[test]
    fn a_window_hides_the_keys_after_the_query_and_before_the_window() {
        let device = crate::qwen3::test_device();
        let state = TransformerState::new(&tiny_config(Some(3)), DType::F32, &device);
        let (seq_len, offset) = (4, 2);
        let bias = state.attention_bias(seq_len, offset).unwrap();
        assert_eq!(bias.dims(), [1, 1, seq_len, offset + seq_len]);
        let bias = values(bias);
        for i in 0..seq_len {
            let query = i + offset;
            for j in 0..offset + seq_len {
                let open = j <= query && query - j < 3;
                let value = bias[i * (offset + seq_len) + j];
                assert_eq!(
                    value,
                    if open { 0.0 } else { f32::NEG_INFINITY },
                    "{query} -> {j}"
                );
            }
        }
    }

    /// Only a captured pass of several tokens is biased; the others take the causal flag.
    #[test]
    fn a_captured_pass_masks_the_keys_after_each_query() {
        let device = crate::qwen3::test_device();
        let cfg = tiny_config(None);
        assert!(
            TransformerState::new(&cfg, DType::F32, &device)
                .attention_bias(3, 2)
                .is_none()
        );
        let state = TransformerState::with_positions(&cfg, 8, DType::F32, &device).for_capture();
        assert!(state.attention_bias(1, 2).is_none());
        let (seq_len, offset) = (3, 2);
        let bias = values(state.attention_bias(seq_len, offset).unwrap());
        for i in 0..seq_len {
            for j in 0..offset + seq_len {
                let value = bias[i * (offset + seq_len) + j];
                if j <= i + offset {
                    assert_eq!(value, 0.0, "{i} -> {j}");
                } else {
                    assert!(value <= -1e9, "{i} -> {j}: {value}");
                }
            }
        }
    }

    /// A stack carried at a scale gives what it gives unscaled, small inputs included, where
    /// the normalizations' epsilon is not negligible.
    #[test]
    fn a_scaled_residual_stream_gives_the_unscaled_output() {
        let device = crate::qwen3::test_device();
        let cfg = tiny_config(None);
        let transformer = Transformer::init(&cfg, &device);
        for std in [1e-3, 1.] {
            let xs = Tensor::<3>::random(
                [1, 3, cfg.hidden_size],
                Distribution::Normal(0., std),
                &device,
            );
            let run = |scale: f32| {
                let mut state =
                    TransformerState::new(&cfg, DType::F32, &device).with_residual_scale(scale);
                values(
                    transformer
                        .forward(xs.clone(), 0, &mut state)
                        .unsqueeze::<4>(),
                )
            };
            let (unscaled, scaled) = (run(1.), run(1. / 32.));
            for (u, s) in unscaled.iter().zip(&scaled) {
                assert!(
                    (u - s).abs() < 1e-4 * u.abs().max(1.),
                    "std {std}: {u} vs {s}"
                );
            }
        }
    }

    /// The bias a captured pass attends through gives what the causal flag gives.
    #[test]
    fn a_captured_pass_matches_the_causal_flag() {
        let device = crate::qwen3::test_device();
        let cfg = tiny_config(None);
        let transformer = Transformer::init(&cfg, &device);
        let xs = Tensor::<3>::random([1, 3, cfg.hidden_size], Distribution::Default, &device);
        let mut causal = TransformerState::new(&cfg, DType::F32, &device);
        let mut captured =
            TransformerState::with_positions(&cfg, 8, DType::F32, &device).for_capture();
        let expected = values(
            transformer
                .forward(xs.clone(), 0, &mut causal)
                .unsqueeze::<4>(),
        );
        let actual = values(transformer.forward(xs, 0, &mut captured).unsqueeze::<4>());
        for (e, a) in expected.iter().zip(&actual) {
            assert!((e - a).abs() < 1e-5, "{e} vs {a}");
        }
    }

    /// Deterministic values in `[-1, 1)`: a host LCG, so two models built in the same order get
    /// the same weights.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32 / 8_388_608.) - 1.
        }

        fn values(&mut self, len: usize, scale: f32, offset: f32) -> Vec<f32> {
            (0..len).map(|_| offset + scale * self.next()).collect()
        }
    }

    /// Every float parameter, deterministic, in `dtype`.
    struct NormWeights {
        rng: Lcg,
        dtype: DType,
    }

    impl burn::module::ModuleMapper for NormWeights {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let shape = param.lazy_shape();
            let device = param.lazy_device();
            // Norm weights around 1, and the dense projections of a CPU run small enough to
            // keep about a unit gain at the widths here.
            let values = if D == 1 {
                self.rng.values(shape.num_elements(), 0.3, 1.)
            } else {
                self.rng.values(shape.num_elements(), 0.1, 0.)
            };
            let tensor =
                Tensor::<D>::from_data(TensorData::new(values, shape), &device).cast(self.dtype);
            let id = param.id;
            param.transform_for_load(tensor, id)
        }
    }

    /// Random matrices quantized as the checkpoint's would be, Q6_K for the value and down
    /// projections and Q4_K for the others, made once and handed out by name.
    struct RandomBlocks(std::collections::HashMap<String, TensorData>);

    impl RandomBlocks {
        fn new(cfg: &TransformerConfig) -> Self {
            use crate::qwen3::quantization::{BlockKind, quantize};
            let mut rng = Lcg(0x000B_10C5);
            let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
            let (q, kv) = (
                cfg.num_attention_heads * cfg.head_dim,
                cfg.num_key_value_heads * cfg.head_dim,
            );
            let mut blocks = std::collections::HashMap::new();
            for layer in 0..cfg.num_hidden_layers {
                for (tensor, rows, cols) in [
                    ("self_attn.q_proj", q, h),
                    ("self_attn.k_proj", kv, h),
                    ("self_attn.v_proj", kv, h),
                    ("self_attn.o_proj", h, q),
                    ("mlp.gate_proj", i, h),
                    ("mlp.up_proj", i, h),
                    ("mlp.down_proj", h, i),
                ] {
                    let kind = if matches!(tensor, "self_attn.v_proj" | "mlp.down_proj") {
                        BlockKind::Q6K
                    } else {
                        BlockKind::Q4K
                    };
                    // About a unit gain: entries of standard deviation 1 / sqrt(cols).
                    let scale = (3. / cols as f32).sqrt();
                    let words = quantize(kind, &rng.values(rows * cols, scale, 0.));
                    let len = words.len();
                    blocks.insert(
                        format!("m.layers.{layer}.{tensor}.weight"),
                        TensorData::new(words, [len]),
                    );
                }
            }
            Self(blocks)
        }
    }

    impl crate::qwen3::kquant::BlockSource for RandomBlocks {
        fn blocks(&self, name: &str, _rows: usize, _cols: usize) -> Option<TensorData> {
            self.0.get(name).cloned()
        }
    }

    /// A stack whose projections are blocks, as wide as the blocks need, running `kernels`.
    fn block_stack(
        cfg: &TransformerConfig,
        blocks: &RandomBlocks,
        kernels: Kernels,
        dtype: DType,
        device: &Device,
    ) -> Transformer {
        let mut stack = Transformer::init_with(cfg, "m", Weights::Blocks(blocks), kernels, device)
            .map(&mut NormWeights { rng: Lcg(7), dtype });
        stack.pack_norms();
        stack
    }

    fn block_config() -> TransformerConfig {
        TransformerConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.,
            max_position_embeddings: 64,
            hidden_act: Activation::Silu,
            attention_bias: false,
            qk_norm: true,
            layer_scale: false,
            sliding_window: None,
        }
    }

    /// The largest difference between `a` and `b`, over the largest magnitude of `a`.
    fn relative_error(a: &[f32], b: &[f32]) -> f32 {
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let err = a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        err / scale
    }

    /// The fused kernels compute what the composed operations they replace compute: a prompt,
    /// then decode steps over a fixed cache as the talker's captured step runs them, then single
    /// tokens at known positions as the code predictor's passes run them, at the scale the code
    /// predictor carries its residual stream at in f16 too. On a GPU the projections are blocks,
    /// so the fused projections and the gated matvec are held to the separate ones; on a CPU
    /// only the norms and the attention have a fused form.
    #[test]
    fn the_fused_kernels_compute_what_the_composed_ones_do() {
        let device = crate::qwen3::test_device();
        let gpu = burn_kquant::available(&device);
        let cfg = block_config();
        let dtypes: &[(DType, f32)] = if gpu {
            &[(DType::F32, 2e-3), (DType::F16, 2e-2)]
        } else {
            &[(DType::F32, 2e-3)]
        };
        let blocks = RandomBlocks::new(&cfg);
        for &(dtype, tolerance) in dtypes {
            let build = |kernels| {
                if gpu {
                    block_stack(&cfg, &blocks, kernels, dtype, &device)
                } else {
                    Transformer::init_with(&cfg, "m", Weights::Dense, kernels, &device)
                        .map(&mut NormWeights { rng: Lcg(7), dtype })
                }
            };
            let stacks = [build(Kernels::Fused), build(Kernels::Composed)];
            let mut rng = Lcg(11);
            let prompt = Tensor::<3>::from_data(
                TensorData::new(
                    rng.values(6 * cfg.hidden_size, 1., 0.),
                    [1, 6, cfg.hidden_size],
                ),
                &device,
            )
            .cast(dtype);
            let steps: Vec<Tensor<3>> = (0..4)
                .map(|_| {
                    Tensor::<3>::from_data(
                        TensorData::new(
                            rng.values(cfg.hidden_size, 1., 0.),
                            [1, 1, cfg.hidden_size],
                        ),
                        &device,
                    )
                    .cast(dtype)
                })
                .collect();
            for scale in [1., 1. / 32.] {
                let run = |stack: &Transformer| {
                    let mut out = Vec::new();
                    // A prompt then steps at positions held on the device, as the talker
                    // runs them.
                    let mut state = TransformerState::new_fixed(&cfg, 16, dtype, &device)
                        .with_residual_scale(scale);
                    out.push(stack.forward(prompt.clone(), 0, &mut state));
                    for (i, step) in steps.iter().enumerate() {
                        let pos = Tensor::<1, Int>::from_data([6 + i as i64], &device);
                        out.push(step_at(stack, step.clone(), &pos, &mut state));
                    }
                    // Two tokens, then one token a pass at known positions, as the code
                    // predictor runs them.
                    let mut state = TransformerState::with_positions(&cfg, 16, dtype, &device)
                        .for_capture()
                        .with_residual_scale(scale);
                    out.push(stack.forward(prompt.clone().narrow(1, 0, 2), 0, &mut state));
                    for (i, step) in steps.iter().enumerate() {
                        out.push(stack.forward(step.clone(), 2 + i, &mut state));
                    }
                    out.into_iter()
                        .map(|t| values(t.cast(DType::F32).unsqueeze::<4>()))
                        .collect::<Vec<_>>()
                };
                let [fused, composed] = [run(&stacks[0]), run(&stacks[1])];
                for (pass, (f, c)) in fused.iter().zip(&composed).enumerate() {
                    let err = relative_error(c, f);
                    assert!(
                        err < tolerance,
                        "{dtype:?}, scale {scale}, pass {pass}: relative error {err}"
                    );
                }
            }
        }
    }
}
