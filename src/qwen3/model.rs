//! The Qwen3-TTS talker and its code predictor.
//!
//! Three flavors of checkpoints exist, all handled by [`Qwen3Tts`]:
//!
//! - `CustomVoice`: a set of predefined speakers, see [`Qwen3Tts::supported_speakers`],
//!   optionally steered with a natural language instruction (1.7B only),
//! - `VoiceDesign`: the voice is described by a natural language instruction,
//! - `Base`: the voice is cloned from a recording, through its speaker embedding
//!   ([`Qwen3Tts::speaker_embedding`], [`Voice::Embedding`]) and, for a closer match, its
//!   transcript and codes fed to the talker as an in-context example ([`IclReference`]).
//!
//! Text has to be tokenized with the Qwen2/Qwen3 tokenizer and wrapped in the chat template used
//! by the reference implementation, see [`Prompt`].

// `slice_assign` takes one range per dimension, in an array: one for a one-dimensional tensor.
#![allow(clippy::single_range_in_vec_init)]

use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use burn::tensor::{DType, Distribution, Graph, IndexingUpdateOp, capture};
use burn_store::{FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleSnapshot, SafetensorsStore};

use crate::qwen3::Kernels;
use crate::qwen3::config::{Activation, CodePredictorConfig, Config, Dialect, TalkerConfig};
use crate::qwen3::kquant::{self, QLinear, Weights};
use crate::qwen3::quantization::{
    BlockCache, CheckpointBlocks, Precision, Safetensors, ZeroBlocks,
};
use crate::qwen3::sampling::{MASKED, Sampling};
use crate::qwen3::speaker_encoder::{MelConfig, SpeakerEncoder, mel_spectrogram};
use crate::qwen3::transformer::{Transformer, TransformerConfig, TransformerState};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use burn_std::RuntimeKind;

impl CodePredictorConfig {
    fn transformer_config(&self) -> TransformerConfig {
        TransformerConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            // The code predictor only ever sees `num_code_groups + 1` positions.
            max_position_embeddings: self.num_code_groups + 1,
            hidden_act: self.hidden_act,
            attention_bias: self.attention_bias,
            qk_norm: true,
            layer_scale: false,
            sliding_window: None,
        }
    }
}

impl TalkerConfig {
    fn transformer_config(&self) -> TransformerConfig {
        TransformerConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            max_position_embeddings: self.max_position_embeddings,
            hidden_act: self.hidden_act,
            attention_bias: self.attention_bias,
            qk_norm: true,
            layer_scale: false,
            sliding_window: None,
        }
    }
}

/// Two-layer MLP projecting text embeddings to the talker dimension.
#[derive(Module, Debug)]
struct ResizeMlp {
    linear_fc1: Linear,
    linear_fc2: Linear,
    #[module(skip)]
    act: Activation,
}

impl ResizeMlp {
    fn init(
        input_size: usize,
        intermediate_size: usize,
        output_size: usize,
        act: Activation,
        device: &Device,
    ) -> Self {
        Self {
            linear_fc1: crate::qwen3::linear_config(input_size, intermediate_size).init(device),
            linear_fc2: crate::qwen3::linear_config(intermediate_size, output_size).init(device),
            act,
        }
    }

    fn forward(&self, xs: Tensor<3>) -> Tensor<3> {
        let hidden = self.act.forward(self.linear_fc1.forward(xs));
        self.linear_fc2.forward(hidden)
    }
}

/// What the code predictor carries its residual stream at in `dtype`, see
/// [`TransformerState::with_residual_scale`]: 1/32 in f16, as is everywhere else.
///
/// The first pass of the 0.6B checkpoints' code predictor, on the talker's hidden state, puts
/// 1.46e5 into the MLP of its third layer and 5.0e4 into its residual stream, where f16 ends
/// at 6.55e4: the pass filled with infinities, then NaNs, and every frame's codes came out as
/// noise. At 1/32 they are 4.6e3 and 1.6e3. The talker stays under 1.4e3 unscaled. Computing
/// the code predictor in f32 instead would cost Vulkan, whose f32 matrix products cannot use
/// its matrix units, more than the rest of the frame.
fn code_predictor_residual_scale(dtype: DType) -> f32 {
    if dtype == DType::F16 { 1. / 32. } else { 1. }
}

#[derive(Module, Debug)]
struct CodePredictorBackbone {
    /// One embedding table per predicted codebook, in the talker dimension.
    codec_embedding: Vec<Embedding>,
    transformer: Transformer,
}

/// Predicts the codebooks `1..num_code_groups` of a frame from the talker hidden state and the
/// embedding of the first codebook entry.
#[derive(Module, Debug)]
struct CodePredictor {
    model: CodePredictorBackbone,
    lm_head: Vec<QLinear>,
    /// Maps talker-sized embeddings to the code predictor dimension when they differ.
    small_to_mtp_projection: Option<Linear>,
}

impl CodePredictor {
    fn init(
        cfg: &CodePredictorConfig,
        talker_hidden_size: usize,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        let n = cfg.num_code_groups - 1;
        Self {
            model: CodePredictorBackbone {
                codec_embedding: (0..n)
                    .map(|_| EmbeddingConfig::new(cfg.vocab_size, talker_hidden_size).init(device))
                    .collect(),
                transformer: Transformer::init_with(
                    &cfg.transformer_config(),
                    "talker.code_predictor.model",
                    weights,
                    kernels,
                    device,
                ),
            },
            lm_head: (0..n)
                .map(|j| {
                    let config = crate::qwen3::linear_config(cfg.hidden_size, cfg.vocab_size)
                        .with_bias(false);
                    let name = format!("talker.code_predictor.lm_head.{j}.weight");
                    QLinear::init(&config, &name, weights, device)
                })
                .collect(),
            small_to_mtp_projection: (cfg.hidden_size != talker_hidden_size).then(|| {
                crate::qwen3::linear_config(talker_hidden_size, cfg.hidden_size).init(device)
            }),
        }
    }

    fn project(&self, xs: Tensor<3>) -> Tensor<3> {
        match &self.small_to_mtp_projection {
            Some(projection) => projection.forward(xs),
            None => xs,
        }
    }

    /// Predicts the codebooks `1..num_code_groups` of a frame from `first`, the talker hidden
    /// state and the embedding of the frame's first code (1, 2, talker_hidden_size), drawing
    /// from `noise`, one vocabulary-sized row per pass.
    ///
    /// One pass per codebook, the first on both tokens and each other on the embedding of the
    /// code the previous one sampled, over a cache that lives only as long as the frame:
    /// `state` is the empty state the passes start from. Writes nothing, so that it can be
    /// captured: returns the codes (num_code_groups - 1) and the sum of the embeddings of all
    /// the frame's codes (1, 1, talker_hidden_size), the next talker input but for its text.
    fn predict(
        &self,
        first: Tensor<3>,
        noise: &Tensor<1>,
        state: &TransformerState,
        sampling: &Sampling,
    ) -> CodePredictorOutput {
        let mut state = state.clone();
        let mut acc = first.clone().narrow(1, 1, 1);
        let mut xs = first;
        let mut offset = 0;
        let mut codes = Vec::with_capacity(self.lm_head.len());
        for (pass, lm_head) in self.lm_head.iter().enumerate() {
            let hidden = self
                .model
                .transformer
                .forward(self.project(xs), offset, &mut state);
            let len = hidden.dims()[1];
            offset += len;
            let logits = lm_head
                .forward(hidden.narrow(1, len - 1, 1))
                .cast(DType::F32);
            let vocab = logits.dims()[2];
            let noise = noise.clone().narrow(0, pass * vocab, vocab);
            let code = sampling.draw(logits.reshape([vocab]), noise);
            let embed = self.model.codec_embedding[pass].forward(code.clone().reshape([1, 1]));
            acc = acc + embed.clone();
            xs = embed;
            codes.push(code);
        }
        (Tensor::cat(codes, 0), acc)
    }
}

/// The text embedding is not here: it stays in the checkpoint, see [`TextTable`].
#[derive(Module, Debug)]
struct TalkerBackbone {
    codec_embedding: Embedding,
    transformer: Transformer,
}

#[derive(Module, Debug)]
struct Talker {
    model: TalkerBackbone,
    /// `None` for a checkpoint whose text table holds the projected rows, see
    /// [`crate::qwen3::gguf`].
    text_projection: Option<ResizeMlp>,
    codec_head: QLinear,
    code_predictor: CodePredictor,
}

impl Talker {
    /// Samples the first code of a frame out of `hidden`, the talker hidden state at the
    /// position before it (1, 1, hidden_size). Returns the code (1) and the input of the code
    /// predictor for the frame, the hidden state and the embedding of the code
    /// (1, 2, hidden_size), for [`Qwen3Tts::start_frame`] to keep.
    ///
    /// The frame's `bias` says what must not be sampled and `generated` what the repetition
    /// penalty applies to. Writes nothing, so that it can be captured.
    fn sample_code0(
        &self,
        hidden: Tensor<3>,
        frame: &FrameState,
        sampling: &Sampling,
        repetition_penalty: f32,
    ) -> (Tensor<1, Int>, Tensor<3>) {
        let logits = self.codec_head.forward(hidden.clone()).cast(DType::F32);
        let vocab = logits.dims()[2];
        let mut logits = logits.reshape([vocab]);
        if repetition_penalty != 1. {
            // The logits of the tokens already generated are divided by the penalty when
            // positive and multiplied by it otherwise.
            let scale = logits
                .clone()
                .greater_equal_elem(0.)
                .float()
                .mul_scalar(1. / repetition_penalty - repetition_penalty)
                .add_scalar(repetition_penalty);
            let factor = (scale.sub_scalar(1.) * frame.generated.clone()).add_scalar(1.);
            logits = logits * factor;
        }
        let logits = logits + frame.bias.clone();
        let len = frame.noise.dims()[0];
        let noise = frame.noise.clone().narrow(0, len - vocab, vocab);
        let undecided = undecided(logits.clone());
        let code = sampling.draw(logits, noise);
        let embed = self
            .model
            .codec_embedding
            .forward(code.clone().reshape([1, 1]));
        (
            Tensor::cat(vec![code, undecided], 0),
            Tensor::cat(vec![hidden, embed], 1),
        )
    }

    /// The talker's decode step: the input `xs` (1, 1, hidden_size) at the position `pos`
    /// holds, over the fixed cache of `state`, then the sampling of the first code of the next
    /// frame, see [`Self::sample_code0`]. Writes nothing, so that it can be captured: returns
    /// the code with how undecided its draw was, the code predictor's input and the step's keys
    /// and values for the host to store, see [`Transformer::forward_step`].
    fn step(
        &self,
        xs: Tensor<3>,
        pos: &Tensor<1, Int>,
        state: &TransformerState,
        frame: &FrameState,
        (sampling, repetition_penalty): (&Sampling, f32),
    ) -> TalkerOutput {
        let (hidden, kv) = self.model.transformer.forward_step(xs, pos, state);
        let (drawn, first) = self.sample_code0(hidden, frame, sampling, repetition_penalty);
        (drawn, first, kv)
    }
}

/// How undecided a draw from `logits` (vocab,) is, in thousandths of a nat: the entropy of what
/// they say at [`UNDECIDED_TEMPERATURE`], as a one-element tensor.
///
/// Always at that temperature and not at the one the draw is made with, so that the figure means
/// the same whatever a request asks for. An integer, so that it travels with the codes.
fn undecided(logits: Tensor<1>) -> Tensor<1, Int> {
    let log = log_softmax(logits.div_scalar(UNDECIDED_TEMPERATURE), 0);
    // A masked token adds nothing: its probability is zero, and the logarithm finite.
    (log.clone().exp() * log).sum().mul_scalar(-1000.).int()
}

/// The root of the `model.safetensors` file of a Qwen3-TTS checkpoint.
#[derive(Module, Debug)]
pub struct Model {
    talker: Talker,
    /// Only the Base checkpoints ship it.
    speaker_encoder: Option<SpeakerEncoder>,
}

impl Model {
    /// The model `cfg` describes, the talker's and the code predictor's projections and heads
    /// kept as `weights` says, their stacks running `kernels`.
    ///
    /// `projected_text` says whether the text table holds the projected rows, so that the
    /// talker has no text projection of its own.
    fn init(
        cfg: &Config,
        weights: Weights<'_>,
        kernels: Kernels,
        projected_text: bool,
        device: &Device,
    ) -> Result<Self, String> {
        let tc = &cfg.talker_config;
        let talker = Talker {
            model: TalkerBackbone {
                codec_embedding: EmbeddingConfig::new(tc.vocab_size, tc.hidden_size).init(device),
                transformer: Transformer::init_with(
                    &tc.transformer_config(),
                    "talker.model",
                    weights,
                    kernels,
                    device,
                ),
            },
            text_projection: (!projected_text).then(|| {
                ResizeMlp::init(
                    tc.text_hidden_size,
                    tc.text_hidden_size,
                    tc.hidden_size,
                    tc.hidden_act,
                    device,
                )
            }),
            codec_head: QLinear::init(
                &crate::qwen3::linear_config(tc.hidden_size, tc.vocab_size).with_bias(false),
                "talker.codec_head.weight",
                weights,
                device,
            ),
            code_predictor: CodePredictor::init(
                &tc.code_predictor_config,
                tc.hidden_size,
                weights,
                kernels,
                device,
            ),
        };
        let speaker_encoder = cfg
            .speaker_encoder_config
            .as_ref()
            .map(|cfg| SpeakerEncoder::init(cfg, device))
            .transpose()?;
        Ok(Self {
            talker,
            speaker_encoder,
        })
    }

    /// Readies the weights for the fused kernels once they hold the checkpoint's, see
    /// [`Transformer::pack_norms`].
    fn pack_norms(&mut self) {
        self.talker.model.transformer.pack_norms();
        self.talker.code_predictor.model.transformer.pack_norms();
    }
}

/// The number of layers of the talker's stack and of the code predictor's, which the mix of
/// block kinds depends on.
fn stack_layers(cfg: &Config) -> (usize, usize) {
    let tc = &cfg.talker_config;
    (
        tc.num_hidden_layers,
        tc.code_predictor_config.num_hidden_layers,
    )
}

/// The talker's text embedding table, which stays in the checkpoint: a prompt reads the
/// rows it needs from the file and uploads them.
///
/// The table is a third of the talker's parameters, 151 936 rows of 2048 (622 MB in bf16),
/// and only the prompt reads it, a few hundred rows a request. On the device it would hold
/// those 622 MB for the life of the process; from the file a prompt costs a few hundred
/// reads of 4 KB, which the page cache serves after the first.
struct TextTable {
    /// `None` for a zeroed model, see [`Qwen3Tts::zeroed`], whose rows are all zero.
    file: Option<File>,
    /// The projected rows of a GGUF checkpoint, read from there rather than from `file`.
    gguf: Option<crate::qwen3::gguf::TextRows>,
    /// Where its first row starts in the file.
    start: u64,
    rows: usize,
    width: usize,
    /// The dtype the checkpoint stores it in.
    dtype: DType,
}

impl TextTable {
    const NAME: &str = "talker.model.text_embedding.weight";

    /// Finds the table in the header of the safetensors file at `path`, which must hold it
    /// as `rows` rows of `width`.
    fn open(path: &Path, rows: usize, width: usize) -> Result<Self, String> {
        #[derive(serde::Deserialize)]
        struct Entry {
            dtype: String,
            shape: Vec<usize>,
            data_offsets: [u64; 2],
        }
        let fail = |err: &dyn std::fmt::Display| {
            format!("reading the text embedding of {}: {err}", path.display())
        };
        let mut file = File::open(path).map_err(|e| fail(&e))?;
        let mut len = [0; 8];
        file.read_exact(&mut len).map_err(|e| fail(&e))?;
        let len = u64::from_le_bytes(len);
        // A header is tens of kilobytes; this bounds what a corrupt length would allocate.
        if len > 1 << 26 {
            return Err(fail(&format!("its header claims {len} bytes")));
        }
        let mut header = vec![0; len as usize];
        file.read_exact(&mut header).map_err(|e| fail(&e))?;
        let mut header: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&header).map_err(|e| fail(&e))?;
        let entry = header
            .remove(Self::NAME)
            .ok_or_else(|| fail(&format!("no {}", Self::NAME)))?;
        let entry: Entry = serde_json::from_value(entry).map_err(|e| fail(&e))?;
        let dtype = match entry.dtype.as_str() {
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            other => return Err(fail(&format!("it is stored as {other}"))),
        };
        let [begin, end] = entry.data_offsets;
        let bytes = (rows * width * dtype.size()) as u64;
        if entry.shape != [rows, width] || end.checked_sub(begin) != Some(bytes) {
            return Err(fail(&format!(
                "it is {:?} over bytes {begin}..{end}, the configuration says [{rows}, {width}]",
                entry.shape
            )));
        }
        Ok(Self {
            file: Some(file),
            gguf: None,
            start: 8 + len + begin,
            rows,
            width,
            dtype,
        })
    }

    /// A table of `rows` rows of `width`, every one zero, as if stored in `dtype`.
    fn zeroed(rows: usize, width: usize, dtype: DType) -> Self {
        Self {
            file: None,
            gguf: None,
            start: 0,
            rows,
            width,
            dtype,
        }
    }

    /// The projected rows of a GGUF checkpoint, see [`crate::qwen3::gguf`].
    fn gguf(rows: crate::qwen3::gguf::TextRows) -> Self {
        Self {
            file: None,
            start: 0,
            rows: rows.rows(),
            width: rows.width(),
            dtype: DType::F32,
            gguf: Some(rows),
        }
    }

    /// Its size in the file.
    fn bytes(&self) -> u64 {
        if let Some(rows) = &self.gguf {
            return rows.bytes();
        }
        (self.rows * self.width * self.dtype.size()) as u64
    }

    /// The rows of `ids`, (1, len, width) in `dtype`.
    fn rows(&self, ids: &[u32], dtype: DType) -> Result<TensorData, String> {
        if let Some(rows) = &self.gguf {
            return Ok(rows.read(ids)?.convert_dtype(dtype));
        }
        let row = self.width * self.dtype.size();
        let mut bytes = vec![0; ids.len() * row];
        for (&id, out) in ids.iter().zip(bytes.chunks_exact_mut(row)) {
            if id as usize >= self.rows {
                return Err(format!(
                    "token {id} is past the {} rows of the text embedding",
                    self.rows
                ));
            }
            let Some(mut file) = self.file.as_ref() else {
                continue;
            };
            file.seek(SeekFrom::Start(self.start + u64::from(id) * row as u64))
                .and_then(|_| file.read_exact(out))
                .map_err(|e| format!("reading the text embedding of token {id}: {e}"))?;
        }
        // The conversion the load makes for the weights it uploads (`FloatCastAdapter`, and
        // `HalfCast` with the same arithmetic), so the rows are what the device would hold.
        Ok(
            TensorData::from_bytes_vec(bytes, [1, ids.len(), self.width], self.dtype)
                .convert_dtype(dtype),
        )
    }
}

/// Speaker conditioning of a prompt.
#[derive(Debug, Clone, Copy)]
pub enum Voice<'a> {
    /// No speaker conditioning: VoiceDesign models, or Base models without cloning.
    None,
    /// One of the predefined speakers of a CustomVoice model, see
    /// [`Qwen3Tts::supported_speakers`].
    Speaker(&'a str),
    /// A speaker embedding of shape `(hidden_size,)` for the Base models, see
    /// [`Qwen3Tts::speaker_embedding`].
    Embedding(&'a Tensor<1>),
}

/// In-context voice cloning reference for the Base models: the talker continues a transcript
/// and the codes of its recording, and keeps the voice.
#[derive(Debug, Clone, Copy)]
pub struct IclReference<'a> {
    /// Tokens of `<|im_start|>assistant\n{reference transcript}<|im_end|>\n`.
    pub ref_ids: &'a [u32],
    /// The codes of the reference recording, laid out frame by frame with `num_code_groups`
    /// per frame, as [`SpeechTokenizer::encode`](crate::qwen3::speech_tokenizer::SpeechTokenizer::encode)
    /// returns them.
    pub ref_codes: &'a [u32],
}

/// Inputs of one text-to-speech request.
///
/// The token sequences follow the chat template of the reference implementation and must be
/// produced by the Qwen tokenizer without any extra special tokens:
///
/// - `input_ids`: `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`,
/// - `instruct_ids`: `<|im_start|>user\n{instruction}<|im_end|>\n`.
#[derive(Debug, Clone, Copy)]
pub struct Prompt<'a> {
    pub input_ids: &'a [u32],
    pub instruct_ids: Option<&'a [u32]>,
    /// One of [`Qwen3Tts::supported_languages`], `None` or `"auto"` for automatic detection.
    pub language: Option<&'a str>,
    pub voice: Voice<'a>,
    /// The in-context example of a voice clone, Base models only.
    pub icl: Option<IclReference<'a>>,
    /// With `non_streaming_mode` the whole text is part of the prefix. Otherwise only its
    /// first token is and the rest is fed one token per generated frame, which is how the
    /// reference implementation runs voice cloning.
    pub non_streaming_mode: bool,
}

/// The temperature [`undecided`] looks at the talker's scores with, the one the checkpoints'
/// `generation_config.json` gives.
const UNDECIDED_TEMPERATURE: f32 = 0.9;

/// What a generation does after a frame, see [`Qwen3Tts::generate_with_callback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Next {
    /// Generates the next frame.
    Go,
    /// Ends the generation, this frame included.
    Stop,
    /// Keeps only this many of the frames so far, one at least, and goes on after them.
    Back(usize),
    /// Puts these frames, one at least, in the place of all there are, and goes on after them.
    Take(Vec<Vec<u32>>),
}

#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of codec frames to generate, 12.5 of them per second of audio. The
    /// default matches the `generation_config.json` of the checkpoints.
    pub max_new_tokens: usize,
    /// Sampling of the first codebook by the talker.
    pub sampling: Sampling,
    /// Sampling of the other codebooks by the code predictor.
    pub subtalker_sampling: Sampling,
    /// Penalty applied to the first-codebook tokens already generated, 1 disables it.
    pub repetition_penalty: f32,
    /// Seeds the device's random number generator, which the sampling draws its noise from.
    pub seed: u64,
    /// Positions the talker's cache holds at the least, 0 for what the prompt asks.
    ///
    /// The decode step attends over the whole cache, so its kernels are keyed on the cache's
    /// size and each size a generation can grow to is tuned on its first use. A warm-up sets
    /// this to reach those sizes in a few frames rather than in minutes of speech.
    pub min_capacity: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 8192,
            // The checkpoints' `generation_config.json` says 0.9. At 0.7 the CustomVoice ones
            // speak nonsense less than half as often, as lively as before.
            sampling: Sampling::TopKThenTopP {
                k: 50,
                p: 1.0,
                temperature: 0.7,
            },
            subtalker_sampling: Sampling::TopKThenTopP {
                k: 50,
                p: 1.0,
                temperature: 0.9,
            },
            repetition_penalty: 1.05,
            seed: 299792458,
            min_capacity: 0,
        }
    }
}

/// Number of frames the end-of-speech token is suppressed for, as in the reference
/// implementation (`min_new_tokens`).
const MIN_NEW_TOKENS: usize = 2;

/// Number of special (non acoustic) entries at the end of the talker codec vocabulary.
const NUM_SPECIAL_CODEC_TOKENS: usize = 1024;

/// Refuses a talker vocabulary without room for the special tokens, or without its end of
/// speech token.
fn check_vocab(cfg: &Config) -> Result<(), String> {
    let tc = &cfg.talker_config;
    if tc.vocab_size <= NUM_SPECIAL_CODEC_TOKENS || tc.codec_eos_token_id as usize >= tc.vocab_size
    {
        return Err(format!(
            "unexpected talker vocab size {} for eos token {}",
            tc.vocab_size, tc.codec_eos_token_id
        ));
    }
    Ok(())
}

/// What the passes of a frame read besides the model and the talker's cache, and what the host
/// keeps of what they return: the sampled codes, the noise the sampling draws from and the
/// embeddings handed from the talker to the code predictor and back.
///
/// The host writes these buffers, in place, between passes. A captured pass reads them where
/// they were when it was recorded and writes none of them: Burn writes nothing in place while
/// it captures, so a pass that wrote here would write a buffer of its own, which every replay
/// would write again and nothing would read. Each pass returns what it computes instead, and
/// the host copies that into the frame after it, see [`Qwen3Tts::start_frame`] and
/// [`Qwen3Tts::end_frame`]. The sixteen samplings of a frame all happen on the device this way,
/// and the host reads the codes once per frame.
struct FrameState {
    /// The codes of the frame being generated, one per codebook, then how undecided the draw of
    /// the first one was, see [`undecided`]: one tensor, for the host to read at once.
    codes: Tensor<1, Int>,
    /// Uniform noise for the draws of a frame, one vocabulary-sized row per codebook: the rows
    /// of the code predictor first, the talker's last.
    noise: Tensor<1>,
    /// Added to the talker logits: [`MASKED`] for the tokens that must not be sampled.
    bias: Tensor<1>,
    /// 1 at the first-codebook tokens generated so far, for the repetition penalty.
    generated: Tensor<1>,
    /// A one, what marks a token in `generated`.
    one: Tensor<1>,
    /// The input of the code predictor, the talker hidden state and the embedding of the first
    /// code: (1, 2, talker_hidden_size).
    first: Tensor<3>,
    /// The sum of the embeddings of the codes of the frame, which is the next talker input but
    /// for its text: (1, 1, talker_hidden_size).
    acc: Tensor<3>,
}

impl FrameState {
    fn new(tc: &TalkerConfig, dtype: DType, device: &Device) -> Self {
        let n = tc.num_code_groups;
        let code_vocab = tc.code_predictor_config.vocab_size;
        let hidden = tc.hidden_size;
        let f32 = (device, DType::F32);
        Self {
            codes: Tensor::zeros([n + 1], device),
            noise: Tensor::zeros([(n - 1) * code_vocab + tc.vocab_size], f32),
            bias: Tensor::zeros([tc.vocab_size], f32),
            generated: Tensor::zeros([tc.vocab_size], f32),
            one: Tensor::ones([1], f32),
            first: Tensor::zeros([1, 2, hidden], (device, dtype)),
            acc: Tensor::zeros([1, 1, hidden], (device, dtype)),
        }
    }
}

/// What the talker's decode step returns: the first code of the next frame and how undecided its
/// draw was (2), see [`undecided`], the code predictor's input for that frame
/// (1, 2, hidden_size), and the step's keys and values (2 × layers, Hkv, 1, D), see
/// [`Talker::step`].
type TalkerOutput = (Tensor<1, Int>, Tensor<3>, Tensor<4>);

/// What the code predictor returns for a frame: the codes of the codebooks after the first
/// (num_code_groups - 1) and the sum of the frame's code embeddings (1, 1, hidden_size), see
/// [`CodePredictor::predict`].
type CodePredictorOutput = (Tensor<1, Int>, Tensor<3>);

/// A pass of either model, captured as a graph and replayed, or run as it is.
///
/// A pass is the same few hundred kernels every frame, on tensors of the same shapes. Captured
/// once, it replays as one dispatch instead of the few hundred operations Burn would otherwise
/// turn into kernels one at a time, which is what bounds the frame rate. A replay reads the very
/// buffers it was recorded with, so a pass reads its inputs from buffers the host rewrites in
/// place, and writes nothing but its own output, which the host copies where the next pass
/// reads it. Run as it is, the same closure gives the same result, one operation at a time:
/// what a model whose graphs are off does, and what a device without graph support does.
enum Pass<T> {
    Captured(Graph<T, Box<dyn FnMut() -> T>>),
    Eager(Box<dyn FnMut() -> T>),
}

impl<T: Clone> Pass<T> {
    /// The pass `run`, captured on `device` when `captured` is set. `settle` reads something
    /// `run` returns: what makes a run happen.
    fn new(
        mut run: Box<dyn FnMut() -> T>,
        captured: bool,
        settle: impl Fn(T),
        device: &Device,
    ) -> Self {
        if !captured {
            return Self::Eager(run);
        }
        // Kernels get compiled and autotuned the first time a pass runs, and a capture keeps
        // every buffer its runs touch, which for the dozens of candidates an autotune
        // benchmarks amounts to gigabytes. Running the pass once beforehand leaves the
        // capture nothing to tune. The pass writes nothing, so running it is harmless.
        settle(run());
        Self::Captured(capture(device, run))
    }

    /// Runs the pass on what its inputs hold now.
    ///
    /// # Safety
    ///
    /// As for [`Graph::replay`]: every buffer a captured pass reads is alive, and written
    /// through the same device client and stream as the replay.
    unsafe fn run(&mut self) -> T {
        match self {
            Self::Captured(graph) => unsafe { graph.replay() }.clone(),
            Self::Eager(run) => run(),
        }
    }

    /// Whether the pass replays as a hardware graph, rather than by running its operations
    /// again; `None` if it was not captured.
    fn is_hardware(&self) -> Option<bool> {
        match self {
            Self::Captured(graph) => Some(graph.is_hardware()),
            Self::Eager(_) => None,
        }
    }
}

/// The code predictor's passes of a frame, as one [`Pass`].
///
/// A frame runs the code predictor once per codebook it predicts, on a single token each time
/// (two the first time), and each pass decides the input of the next. Its cache lives only as
/// long as the frame, so the fifteen passes are one pure computation from the frame's first
/// code and the talker's hidden state to the frame's other codes, and are captured as one.
struct CodePredictorPass {
    pass: Pass<CodePredictorOutput>,
    /// What the pass was made to sample with.
    sampling: Sampling,
}

/// Writes `pos` into the one-element `buffer` in place: the buffer is what a captured graph
/// reads its position from, so it must stay where it is.
fn write_position(buffer: &mut Tensor<1, Int>, pos: usize, device: &Device) {
    let at = Tensor::from_data([pos as i64], device);
    buffer.inplace(|buffer| buffer.slice_assign([0..1], at));
}

/// What the talker's decode step reads besides the model and the frame, which the host writes
/// between steps.
struct TalkerStepState {
    transformer: TransformerState,
    /// The input of the step: (1, 1, hidden_size).
    input: Tensor<3>,
    /// Its position.
    pos: Tensor<1, Int>,
}

/// The decode step of the talker, as a [`Pass`].
///
/// The talker's step is the same computation at a different position every frame, with a cache
/// that grows across frames: its position is held by a device tensor, see
/// [`Transformer::forward_step`], and the input and the position are written in place before
/// every run. The cache is preallocated and the step attends to all of it through a mask
/// hiding the positions from its own on; the step returns its keys and values, which the host
/// stores at the position after the run. The cache starts small, for the prompt and a few
/// hundred frames, and doubles when a generation outgrows it, which moves it and makes the step
/// again. The step ends by sampling the first code of the next frame, see
/// [`Talker::sample_code0`].
struct TalkerStep {
    state: Rc<RefCell<TalkerStepState>>,
    /// The number of positions the cache holds.
    capacity: usize,
    pass: Pass<TalkerOutput>,
    /// What the step was made to sample with.
    sampling: Sampling,
    repetition_penalty: f32,
}

/// The layers [`Qwen3Tts::shorten_talker`] took from a talker, all of them.
pub struct WholeTalker {
    transformer: Transformer,
    layers: usize,
    endless: bool,
}

pub struct Qwen3Tts {
    model: Model,
    text_table: TextTable,
    /// The empty state the code predictor's passes of a frame start from.
    code_predictor_state: TransformerState,
    frame: Rc<RefCell<FrameState>>,
    /// Whether the passes of the code predictor are captured and replayed, see
    /// [`CodePredictorPass`].
    graph_code_predictor: bool,
    code_predictor_pass: Option<CodePredictorPass>,
    /// Whether the talker's decode step is captured and replayed, see [`TalkerStep`].
    graph_talker: bool,
    talker_step: Option<TalkerStep>,
    /// Whether the end of speech token is never sampled, so a generation runs until its
    /// caller stops it or `max_new_tokens`: set on a zeroed model, whose draws are uniform
    /// and would otherwise end a generation at a random frame.
    endless: bool,
    config: Config,
    device: Device,
    dtype: DType,
}

impl Qwen3Tts {
    /// Loads a checkpoint from its `model.safetensors` file, casting the weights to `dtype`.
    /// `read` counts the file's bytes as they are read. On a GPU the talker's and the code
    /// predictor's matrices become blocks (see [`crate::qwen3::precision`]), which a load
    /// keeps in `cache_dir`, when there is one, for the next load to read rather than make.
    pub fn load(
        cfg: &Config,
        weights: &Path,
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
        cache_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let precision = crate::qwen3::precision(device)?;
        let cache = cache_dir.and_then(|dir| BlockCache::path(dir, weights, precision));
        Self::load_as(
            cfg,
            weights,
            dtype,
            device,
            read,
            (precision, cache),
            Kernels::Fused,
        )
    }

    /// [`Self::load`], the talker's and code predictor's matrices kept as `precision` says, in
    /// the block cache at `cache` if there is one, its stacks running `kernels`.
    pub(crate) fn load_as(
        cfg: &Config,
        weights: &Path,
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
        (precision, cache): (Precision, Option<PathBuf>),
        kernels: Kernels,
    ) -> Result<Self, String> {
        check_vocab(cfg)?;
        let (talker_layers, code_predictor_layers) = stack_layers(cfg);
        let blocks = if precision.any_blocks() {
            let blocks = CheckpointBlocks::new(
                Safetensors::open(weights)?,
                precision,
                talker_layers,
                code_predictor_layers,
                Arc::clone(read),
            );
            Some(match cache {
                Some(path) => blocks.with_cache(BlockCache::open(path)),
                None => blocks,
            })
        } else {
            None
        };
        let model_weights = match &blocks {
            Some(blocks) => Weights::Blocks(blocks),
            None => Weights::Dense,
        };
        let text_table = TextTable::open(
            weights,
            cfg.talker_config.text_vocab_size,
            cfg.talker_config.text_hidden_size,
        )?;
        // Never read as part of the load, the table counts as read: the progress of the
        // load is the share of the files' bytes read.
        read.fetch_add(text_table.bytes(), Ordering::Relaxed);
        // The weights go to the persistent pool: exact-fit allocations that live
        // for the process. In the dynamic pools they would share pages with the
        // activations, and a page a weight sits in can never be handed back.
        let (mut model, mut result) = device.memory_persistent_allocations((), |()| {
            let mut model = Model::init(cfg, model_weights, kernels, false, device)?;
            let mut store = SafetensorsStore::from_file(weights)
                .with_from_adapter(
                    crate::qwen3::ReadCounter(Arc::clone(read))
                        .chain(crate::qwen3::CheckpointAdapter)
                        .chain(crate::qwen3::HalfCast { target: dtype })
                        .chain(FloatCastAdapter::to(dtype)),
                )
                .remap(remapper(cfg)?)
                .allow_partial(true);
            let result = model
                .load_from(&mut store)
                .map_err(|err| format!("failed to load {}: {err}", weights.display()))?;
            Ok::<_, String>((model, result))
        })?;
        // The configuration announces the speaker encoder; a checkpoint without any of its
        // weights loads without it, and simply cannot clone.
        let speaker_encoder = |path: &str| path.starts_with("speaker_encoder.");
        if model.speaker_encoder.is_some()
            && !result.applied.iter().any(|path| speaker_encoder(path))
        {
            model.speaker_encoder = None;
            result.missing.retain(|(path, _)| !speaker_encoder(path));
        }
        if let Some(error) = blocks.as_ref().and_then(CheckpointBlocks::error) {
            return Err(format!("failed to load {}: {error}", weights.display()));
        }
        crate::qwen3::check_apply_result("talker", &result)?;
        if let Some(blocks) = blocks {
            blocks.finish();
        }
        model.pack_norms();
        Ok(Self::assemble(cfg, model, text_table, dtype, device))
    }

    /// Loads a checkpoint published as GGUF files (see [`crate::qwen3::gguf`]), casting the
    /// weights it keeps dense to `dtype`. On a GPU the talker's matrices are the file's blocks
    /// and the code predictor's are quantized as they are read, as
    /// [`crate::qwen3::precision`] says; no block cache is needed, since nothing takes long.
    pub fn load_gguf(
        cfg: &Config,
        source: &Arc<crate::qwen3::gguf::GgufCheckpoint>,
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
    ) -> Result<Self, String> {
        check_vocab(cfg)?;
        let precision = crate::qwen3::precision(device)?;
        let (talker_layers, code_predictor_layers) = stack_layers(cfg);
        let blocks = source.blocks(precision, talker_layers, code_predictor_layers);
        let model_weights = if precision.any_blocks() {
            Weights::Blocks(&blocks)
        } else {
            Weights::Dense
        };
        let tc = &cfg.talker_config;
        let text_table = TextTable::gguf(source.text_rows(tc.text_vocab_size, tc.hidden_size));
        // Never read as part of the load, the table counts as read, as from safetensors.
        read.fetch_add(text_table.bytes(), Ordering::Relaxed);
        // In the persistent pool, as from safetensors.
        let (model, result) = device.memory_persistent_allocations((), |()| {
            let mut model = Model::init(cfg, model_weights, Kernels::Fused, true, device)?;
            let packing = precision.any_blocks();
            if packing {
                model = kquant::pack_blocks(model, device);
            }
            let tensors = source.talker_tensors(&blocks.taken(), dtype);
            let (tensors, _) = remapper(cfg)?.remap(tensors);
            let adapter = crate::qwen3::CheckpointAdapter.chain(FloatCastAdapter::to(dtype));
            let result = model.apply(tensors, None, Some(Box::new(adapter)), false);
            if packing {
                model = kquant::pack_dense(model, device);
            }
            model.pack_norms();
            Ok::<_, String>((model, result))
        })?;
        if let Some(error) = source.error() {
            return Err(error);
        }
        crate::qwen3::check_apply_result("talker", &result)?;
        Ok(Self::assemble(cfg, model, text_table, dtype, device))
    }

    /// The model `cfg` describes with every weight zero, in `dtype`, the speaker encoder
    /// included when `cfg` announces one: the shapes, dtypes and layouts of a loaded
    /// checkpoint, so it runs the same kernels without one. Unlike [`Self::load`]'s, its
    /// weights live in the pools a cleanup hands back to the device. Its draws are uniform,
    /// so it never ends a generation by itself.
    pub fn zeroed(cfg: &Config, dtype: DType, device: &Device) -> Result<Self, String> {
        check_vocab(cfg)?;
        let tc = &cfg.talker_config;
        let text_table = TextTable::zeroed(tc.text_vocab_size, tc.text_hidden_size, dtype);
        let (talker_layers, code_predictor_layers) = stack_layers(cfg);
        let blocks = ZeroBlocks {
            precision: crate::qwen3::precision(device)?,
            talker_layers,
            code_predictor_layers,
        };
        let mut model = Model::init(cfg, Weights::Blocks(&blocks), Kernels::Fused, false, device)?
            .map(&mut crate::qwen3::Zeros { dtype });
        model.pack_norms();
        let mut zeroed = Self::assemble(cfg, model, text_table, dtype, device);
        zeroed.endless = true;
        Ok(zeroed)
    }

    /// The model around its weights and its text table, loaded or zeroed.
    fn assemble(
        cfg: &Config,
        model: Model,
        text_table: TextTable,
        dtype: DType,
        device: &Device,
    ) -> Self {
        let code_predictor = &cfg.talker_config.code_predictor_config;
        Self {
            // A pass of one token attends through cubek's kernel over a cache, and the first
            // pass, of two, masks causally without an upload, which a capture cannot hold.
            // Two tokens in the first pass, then one per pass.
            code_predictor_state: TransformerState::with_positions(
                &code_predictor.transformer_config(),
                code_predictor.num_code_groups,
                dtype,
                device,
            )
            .for_capture()
            .with_residual_scale(code_predictor_residual_scale(dtype)),
            frame: Rc::new(RefCell::new(FrameState::new(
                &cfg.talker_config,
                dtype,
                device,
            ))),
            graph_code_predictor: false,
            code_predictor_pass: None,
            graph_talker: false,
            talker_step: None,
            endless: false,
            model,
            text_table,
            config: cfg.clone(),
            device: device.clone(),
            dtype,
        }
    }

    /// Makes the generations from now on capture the talker's decode step as a graph and
    /// replay it, see [`TalkerStep`]. The capture happens at the start of a generation, whose
    /// length decides the size of the cache.
    pub fn enable_talker_graphs(&mut self) {
        self.graph_talker = true;
        self.talker_step = None;
    }

    /// Makes the generations from now on capture the passes of the code predictor as a graph
    /// and replay it, see [`CodePredictorPass`]. The capture happens at the start of the next
    /// generation.
    pub fn enable_code_predictor_graphs(&mut self) {
        self.graph_code_predictor = true;
        self.code_predictor_pass = None;
    }

    /// Turns the captured graphs of the talker's step and of the code predictor on or off for
    /// the generations from now on, to compare a captured run with a plain one.
    #[cfg(test)]
    pub(crate) fn set_graphs(&mut self, talker: bool, code_predictor: bool) {
        self.graph_talker = talker;
        self.graph_code_predictor = code_predictor;
        self.talker_step = None;
        self.code_predictor_pass = None;
    }

    /// How the talker's decode step ran in the last generation, if it was captured: whether
    /// the device replays it as a hardware graph, rather than by running its operations again.
    pub fn talker_graph_is_hardware(&self) -> Option<bool> {
        self.talker_step.as_ref()?.pass.is_hardware()
    }

    /// The same for the passes of the code predictor.
    pub fn code_predictor_graph_is_hardware(&self) -> Option<bool> {
        self.code_predictor_pass.as_ref()?.pass.is_hardware()
    }

    /// Makes sure the talker's cache and step can hold a prompt of `prefix_len` tokens plus
    /// some frames, and that the step samples as `config` says, see [`TalkerStep`].
    fn prepare_talker(&mut self, prefix_len: usize, config: &GenerationConfig) {
        if self.talker_step.as_ref().is_some_and(|step| {
            step.capacity > prefix_len
                && step.capacity >= config.min_capacity
                && step.sampling == config.sampling
                && step.repetition_penalty == config.repetition_penalty
        }) {
            return;
        }
        // The old step replays against the old cache, so it goes before that does, and that goes
        // back to the driver before the new one is made.
        self.release_talker();
        let capacity = (prefix_len + 256)
            .next_power_of_two()
            .max(config.min_capacity.next_power_of_two());
        let cfg = self.config.talker_config.transformer_config();
        let hidden = self.config.talker_config.hidden_size;
        let state = Rc::new(RefCell::new(TalkerStepState {
            transformer: TransformerState::new_fixed(&cfg, capacity, self.dtype, &self.device),
            input: Tensor::zeros([1, 1, hidden], (&self.device, self.dtype)),
            pos: Tensor::zeros([1], &self.device),
        }));
        let pass = self.talker_pass(&state, config);
        self.talker_step = Some(TalkerStep {
            state,
            capacity,
            pass,
            sampling: config.sampling.clone(),
            repetition_penalty: config.repetition_penalty,
        });
    }

    /// The talker's decode step over `state`, the sampling of the first code of the next frame
    /// included, captured if the talker's graphs are on.
    fn talker_pass(
        &self,
        state: &Rc<RefCell<TalkerStepState>>,
        config: &GenerationConfig,
    ) -> Pass<TalkerOutput> {
        let talker = self.model.talker.clone();
        let state = Rc::clone(state);
        let frame = Rc::clone(&self.frame);
        let sampling = config.sampling.clone();
        let repetition_penalty = config.repetition_penalty;
        let run: Box<dyn FnMut() -> TalkerOutput> = Box::new(move || {
            let state = &*state.borrow();
            talker.step(
                state.input.clone(),
                &state.pos,
                &state.transformer,
                &frame.borrow(),
                (&sampling, repetition_penalty),
            )
        });
        Pass::new(
            run,
            self.graph_talker,
            |(code, _, _)| {
                let _ = code.into_data();
            },
            &self.device,
        )
    }

    /// One decode step of the talker: `input` (1, 1, hidden_size) at position `pos`, then the
    /// sampling of the first code of the next frame, which starts that frame, see
    /// [`Self::start_frame`].
    fn talker_step(&mut self, input: Tensor<3>, pos: usize, config: &GenerationConfig) {
        let mut step = self
            .talker_step
            .take()
            .expect("the talker step is prepared at the start of a generation");
        if pos >= step.capacity {
            // The step replays against the old cache, so it goes before that moves.
            let TalkerStep {
                state,
                capacity,
                pass,
                sampling,
                repetition_penalty,
            } = step;
            drop(pass);
            let capacity = capacity * 2;
            state.borrow_mut().transformer.grow(capacity);
            // The copy runs before the smaller cache goes back to the driver.
            if let Err(e) = self.device.sync() {
                log::warn!("syncing the device after growing the cache failed: {e:?}");
            }
            self.device.memory_cleanup();
            let pass = self.talker_pass(&state, config);
            step = TalkerStep {
                state,
                capacity,
                pass,
                sampling,
                repetition_penalty,
            };
        }
        {
            let state = &mut *step.state.borrow_mut();
            let hidden = input.dims()[2];
            // In place: the buffers are what a captured step reads.
            state
                .input
                .inplace(|buffer| buffer.slice_assign([0..1, 0..1, 0..hidden], input));
            write_position(&mut state.pos, pos, &self.device);
        }
        // Safety: every buffer the step reads is kept alive by `step`, by the frame or by the
        // model, the writes before and after go through the same client and stream as the
        // replay, and nothing else touches those buffers in the meantime.
        let (code, first, kv) = unsafe { step.pass.run() };
        // Also in place, for the next step to read. The position is uploaded again rather than
        // taken from a tensor made before the replay, which must not be read after it.
        let at = Tensor::<1, Int>::from_data([pos as i64], &self.device);
        step.state.borrow_mut().transformer.store(kv, at);
        self.start_frame(code, first, step.repetition_penalty);
        self.talker_step = Some(step);
    }

    /// Keeps the first code of a frame and the code predictor's input, which the talker's
    /// step or the prompt's last position returned: the code goes into the frame's codes and
    /// into what the repetition penalty applies to, the input where the code predictor reads
    /// it. In place, as every write of the frame: a captured pass reads the buffers where they
    /// were when it was recorded.
    fn start_frame(&self, drawn: Tensor<1, Int>, first: Tensor<3>, repetition_penalty: f32) {
        let code = drawn.clone().narrow(0, 0, 1);
        let undecided = drawn.narrow(0, 1, 1);
        let frame = &mut *self.frame.borrow_mut();
        let [_, len, hidden] = first.dims();
        frame
            .first
            .inplace(|buffer| buffer.slice_assign([0..1, 0..len, 0..hidden], first));
        if repetition_penalty != 1. {
            let one = frame.one.clone();
            let code = code.clone();
            frame.generated.inplace(|generated| {
                generated.select_assign(0, code, one, IndexingUpdateOp::Assign)
            });
        }
        frame.codes.inplace(|codes| {
            let last = codes.dims()[0] - 1;
            codes
                .slice_assign([0..1], code)
                .slice_assign([last..last + 1], undecided)
        });
    }

    /// Keeps the codes the code predictor returned and the sum of the frame's code
    /// embeddings, see [`Self::start_frame`].
    fn end_frame(&self, (codes, acc): CodePredictorOutput) {
        let frame = &mut *self.frame.borrow_mut();
        let n = codes.dims()[0];
        frame
            .codes
            .inplace(|buffer| buffer.slice_assign([1..n + 1], codes));
        let [_, _, hidden] = acc.dims();
        frame
            .acc
            .inplace(|buffer| buffer.slice_assign([0..1, 0..1, 0..hidden], acc));
    }

    /// Makes the code predictor's passes of a frame sampling as `sampling` says, unless they
    /// already are, see [`CodePredictorPass`].
    fn prepare_code_predictor(&mut self, sampling: &Sampling) {
        if self
            .code_predictor_pass
            .as_ref()
            .is_some_and(|pass| &pass.sampling == sampling)
        {
            return;
        }
        self.code_predictor_pass = None;
        let code_predictor = self.model.talker.code_predictor.clone();
        let state = self.code_predictor_state.clone();
        let frame = Rc::clone(&self.frame);
        let run_sampling = sampling.clone();
        let run: Box<dyn FnMut() -> CodePredictorOutput> = Box::new(move || {
            let frame = &*frame.borrow();
            code_predictor.predict(frame.first.clone(), &frame.noise, &state, &run_sampling)
        });
        let pass = Pass::new(
            run,
            self.graph_code_predictor,
            |(codes, _)| {
                let _ = codes.into_data();
            },
            &self.device,
        );
        self.code_predictor_pass = Some(CodePredictorPass {
            pass,
            sampling: sampling.clone(),
        });
    }

    /// Draws fresh noise for the samplings of a frame, in place: the captured passes read the
    /// buffer where it is.
    fn refresh_noise(&self) {
        let frame = &mut *self.frame.borrow_mut();
        let len = frame.noise.dims()[0];
        let noise = Tensor::random(
            [len],
            Distribution::Uniform(0., 1.),
            (&self.device, DType::F32),
        );
        frame
            .noise
            .inplace(|buffer| buffer.slice_assign([0..len], noise));
    }

    /// Writes what the talker must not sample: the special tokens, except the end of speech
    /// one when `allow_eos` and the model is not `endless`.
    fn write_bias(&self, allow_eos: bool) {
        let allow_eos = allow_eos && !self.endless;
        let tc = &self.config.talker_config;
        let mut bias = vec![0f32; tc.vocab_size];
        for (token, value) in bias
            .iter_mut()
            .enumerate()
            .skip(tc.vocab_size - NUM_SPECIAL_CODEC_TOKENS)
        {
            if token != tc.codec_eos_token_id as usize || !allow_eos {
                *value = MASKED;
            }
        }
        let bias = Tensor::from_data(TensorData::new(bias, [tc.vocab_size]), &self.device);
        self.frame
            .borrow_mut()
            .bias
            .inplace(|buffer| buffer.slice_assign([0..tc.vocab_size], bias));
    }

    /// Writes which first-codebook tokens the repetition penalty applies to.
    fn write_generated(&self, generated: &[u32]) {
        let vocab = self.config.talker_config.vocab_size;
        let mut mask = vec![0f32; vocab];
        for &code in generated {
            if let Some(entry) = mask.get_mut(code as usize) {
                *entry = 1.;
            }
        }
        let mask = Tensor::from_data(TensorData::new(mask, [vocab]), &self.device);
        self.frame
            .borrow_mut()
            .generated
            .inplace(|buffer| buffer.slice_assign([0..vocab], mask));
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn num_code_groups(&self) -> usize {
        self.config.talker_config.num_code_groups
    }

    /// Whether the checkpoint clones voices, through [`speaker_embedding`](Self::speaker_embedding).
    pub fn has_speaker_encoder(&self) -> bool {
        self.model.speaker_encoder.is_some()
    }

    /// The speaker embedding of a mono recording sampled at 24 kHz, `(hidden_size,)` in the
    /// talker's dtype, to use as [`Voice::Embedding`]. Base models only.
    pub fn speaker_embedding(&self, samples: &[f32]) -> Result<Tensor<1>, String> {
        let (Some(encoder), Some(cfg)) = (
            &self.model.speaker_encoder,
            &self.config.speaker_encoder_config,
        ) else {
            return Err(
                "this checkpoint has no speaker encoder, voice cloning needs a Base model"
                    .to_string(),
            );
        };
        let mel_cfg = MelConfig {
            sample_rate: cfg.sample_rate,
            ..Default::default()
        };
        let (mels, frames) = mel_spectrogram(samples, &mel_cfg)?;
        let mels = Tensor::<3>::from_data(
            TensorData::new(mels, [1, frames, mel_cfg.num_mels]),
            &self.device,
        )
        .cast(self.dtype);
        Ok(encoder.forward(mels).squeeze_dim(0))
    }

    /// Names of the predefined speakers, empty for models without any.
    pub fn supported_speakers(&self) -> Vec<&str> {
        let mut speakers: Vec<_> = self
            .config
            .talker_config
            .spk_id
            .keys()
            .map(|s| s.as_str())
            .collect();
        speakers.sort_unstable();
        speakers
    }

    /// Names of the languages accepted by [`Prompt::language`], `"auto"` included. The
    /// dialects are not listed, they are selected through the speaker as in the reference
    /// implementation.
    pub fn supported_languages(&self) -> Vec<&str> {
        let mut languages: Vec<_> = self
            .config
            .talker_config
            .codec_language_id
            .keys()
            .filter(|name| !name.contains("dialect"))
            .map(|s| s.as_str())
            .collect();
        languages.sort_unstable();
        languages.insert(0, "auto");
        languages
    }

    fn ids_tensor(&self, ids: &[u32]) -> Tensor<2, Int> {
        ids_tensor(ids, &self.device)
    }

    /// Text embeddings projected to the talker dimension, shape (1, len, hidden_size).
    fn text_embed(&self, ids: &[u32]) -> Result<Tensor<3>, String> {
        let rows = self.text_table.rows(ids, self.dtype)?;
        let embeddings = Tensor::from_data(rows, (&self.device, self.dtype));
        Ok(match &self.model.talker.text_projection {
            Some(projection) => projection.forward(embeddings),
            None => embeddings,
        })
    }

    /// Codec embeddings, shape (1, len, hidden_size).
    fn codec_embed(&self, ids: &[u32]) -> Tensor<3> {
        self.model
            .talker
            .model
            .codec_embedding
            .forward(self.ids_tensor(ids))
    }

    /// The sum of the embeddings of every codebook of `codes`, laid out frame by frame with
    /// `num_code_groups` per frame: (1, frames, hidden_size). Codebook 0 uses the talker's
    /// table, the others the code predictor's.
    fn frames_embed(&self, codes: &[u32]) -> Result<Tensor<3>, String> {
        let groups = self.num_code_groups();
        if codes.is_empty() || !codes.len().is_multiple_of(groups) {
            return Err(format!(
                "expected a non-empty multiple of {groups} reference codes, got {}",
                codes.len()
            ));
        }
        let column = |group: usize| -> Vec<u32> {
            codes.iter().skip(group).step_by(groups).copied().collect()
        };
        let talker = &self.model.talker;
        let mut acc = talker
            .model
            .codec_embedding
            .forward(self.ids_tensor(&column(0)));
        for group in 1..groups {
            let table = &talker.code_predictor.model.codec_embedding[group - 1];
            acc = acc + table.forward(self.ids_tensor(&column(group)));
        }
        Ok(acc)
    }

    fn speaker_embed(&self, voice: Voice) -> Result<Option<Tensor<3>>, String> {
        match voice {
            Voice::None => Ok(None),
            Voice::Speaker(name) => {
                let name = name.to_lowercase();
                match self.config.talker_config.spk_id.get(&name) {
                    Some(&id) => Ok(Some(self.codec_embed(&[id]))),
                    None => Err(format!(
                        "unknown speaker {name:?}, supported speakers: {:?}",
                        self.supported_speakers()
                    )),
                }
            }
            Voice::Embedding(embedding) => {
                let hidden_size = self.config.talker_config.hidden_size;
                let [size] = embedding.dims();
                if size != hidden_size {
                    return Err(format!(
                        "the speaker embedding has {size} values, the talker expects {hidden_size}"
                    ));
                }
                Ok(Some(embedding.clone().cast(self.dtype).reshape([
                    1,
                    1,
                    hidden_size,
                ])))
            }
        }
    }

    fn language_id(&self, language: Option<&str>, voice: Voice) -> Result<Option<u32>, String> {
        let tc = &self.config.talker_config;
        let language = language.unwrap_or("auto").to_lowercase();
        let mut language_id = if language == "auto" {
            None
        } else {
            match tc.codec_language_id.get(&language) {
                Some(&id) => Some(id),
                None => {
                    return Err(format!(
                        "unknown language {language:?}, supported languages: {:?}",
                        self.supported_languages()
                    ));
                }
            }
        };
        // Dialect speakers switch the language tag to their dialect.
        if let (true, Voice::Speaker(name)) = (language == "chinese" || language == "auto", voice)
            && let Some(Dialect::Name(dialect)) = tc.spk_is_dialect.get(&name.to_lowercase())
        {
            match tc.codec_language_id.get(dialect) {
                Some(&id) => language_id = Some(id),
                None => return Err(format!("unknown dialect {dialect:?} for speaker {name:?}")),
            }
        }
        Ok(language_id)
    }

    /// Builds the prefix embeddings fed to the talker, shape (1, len, hidden_size), together
    /// with the text embeddings to add to the generated frames (`trailing`) and the padding
    /// embedding used once they are exhausted.
    fn build_prompt(&self, prompt: &Prompt) -> Result<(Tensor<3>, Tensor<3>, Tensor<3>), String> {
        let cfg = &self.config;
        let tc = &cfg.talker_config;
        let n = prompt.input_ids.len();
        // <|im_start|>assistant\n {text} <|im_end|>\n<|im_start|>assistant\n
        if n < 8 {
            return Err(format!(
                "input_ids is too short ({n}), it must follow the chat template"
            ));
        }
        let text_ids = &prompt.input_ids[3..n - 5];
        if text_ids.is_empty() {
            return Err("the text to synthesize is empty".to_string());
        }

        let mut parts = Vec::new();
        if let Some(instruct_ids) = prompt.instruct_ids
            && !instruct_ids.is_empty()
        {
            parts.push(self.text_embed(instruct_ids)?);
        }

        let speaker_embed = self.speaker_embed(prompt.voice)?;
        let language_id = self.language_id(prompt.language, prompt.voice)?;

        let special = self.text_embed(&[
            cfg.tts_bos_token_id,
            cfg.tts_eos_token_id,
            cfg.tts_pad_token_id,
        ])?;
        let tts_bos = special.clone().narrow(1, 0, 1);
        let tts_eos = special.clone().narrow(1, 1, 1);
        let tts_pad = special.narrow(1, 2, 1);

        let codec_prefill = match language_id {
            None => vec![
                tc.codec_nothink_id,
                tc.codec_think_bos_id,
                tc.codec_think_eos_id,
            ],
            Some(id) => vec![
                tc.codec_think_id,
                tc.codec_think_bos_id,
                id,
                tc.codec_think_eos_id,
            ],
        };
        let mut codec_input = vec![self.codec_embed(&codec_prefill)];
        if let Some(speaker_embed) = speaker_embed {
            codec_input.push(speaker_embed);
        }
        codec_input.push(self.codec_embed(&[tc.codec_pad_id, tc.codec_bos_id]));
        let codec_input = Tensor::cat(codec_input, 1);
        let k = codec_input.dims()[1];

        // <|im_start|>assistant\n
        let role = self.text_embed(&prompt.input_ids[..3])?;
        // tts_pad * (k - 2) + tts_bos, summed with the codec prefix but its final codec_bos.
        let hidden_size = tc.hidden_size;
        let text_prefix = Tensor::cat(
            vec![
                tts_pad.clone().expand([1, k - 2, hidden_size]),
                tts_bos.clone(),
            ],
            1,
        );
        let prefix = text_prefix + codec_input.clone().narrow(1, 0, k - 1);
        let mut embeds = vec![role, prefix];

        let codec_pad = self.codec_embed(&[tc.codec_pad_id]);
        let codec_bos = codec_input.narrow(1, k - 1, 1);
        let trailing = match prompt.icl {
            Some(icl) => {
                // <|im_start|>assistant\n {reference transcript} <|im_end|>\n
                let m = icl.ref_ids.len();
                if m < 5 {
                    return Err(format!(
                        "ref_ids is too short ({m}), it must follow the chat template"
                    ));
                }
                // The talker reads the reference transcript then the text, over the reference
                // codes: it continues the recording with the text, in the same voice.
                let mut ids = icl.ref_ids[3..m - 2].to_vec();
                ids.extend_from_slice(text_ids);
                let text_embed = Tensor::cat(vec![self.text_embed(&ids)?, tts_eos], 1);
                let codec_embed =
                    Tensor::cat(vec![codec_bos, self.frames_embed(icl.ref_codes)?], 1);
                let text_len = text_embed.dims()[1];
                let codec_len = codec_embed.dims()[1];
                if prompt.non_streaming_mode {
                    let text = text_embed + codec_pad;
                    let codec = codec_embed + tts_pad.clone();
                    embeds.push(Tensor::cat(vec![text, codec], 1));
                    tts_pad.clone()
                } else if text_len > codec_len {
                    embeds.push(text_embed.clone().narrow(1, 0, codec_len) + codec_embed);
                    text_embed.narrow(1, codec_len, text_len - codec_len)
                } else {
                    let padding = tts_pad
                        .clone()
                        .expand([1, codec_len - text_len, hidden_size]);
                    let text_embed = Tensor::cat(vec![text_embed, padding], 1);
                    embeds.push(text_embed + codec_embed);
                    tts_pad.clone()
                }
            }
            None if prompt.non_streaming_mode => {
                let text = Tensor::cat(vec![self.text_embed(text_ids)?, tts_eos], 1) + codec_pad;
                embeds.push(text);
                embeds.push(tts_pad.clone() + codec_bos);
                tts_pad.clone()
            }
            None => {
                embeds.push(self.text_embed(&text_ids[..1])? + codec_bos);
                if text_ids.len() > 1 {
                    Tensor::cat(vec![self.text_embed(&text_ids[1..])?, tts_eos], 1)
                } else {
                    tts_eos
                }
            }
        };
        parts.push(Tensor::cat(embeds, 1));
        Ok((Tensor::cat(parts, 1), trailing, tts_pad))
    }

    /// Predicts the remaining codebooks of the frame [`Self::start_frame`] started, into the
    /// frame's codes.
    fn predict_codes(&mut self) {
        let pass = self
            .code_predictor_pass
            .as_mut()
            .expect("the code predictor is prepared at the start of a generation");
        // Safety: every buffer the pass reads is kept alive by the pass, by the frame or by the
        // model, the writes of the frame and its reads go through the same client and stream as
        // the replay, and nothing else touches those buffers in the meantime.
        let output = unsafe { pass.pass.run() };
        self.end_frame(output);
    }

    /// Generates the codec frames for `prompt`, each frame holding `num_code_groups` codes.
    ///
    /// `on_frame` is called with every generated frame as soon as it is available, which is what
    /// the streaming mode of the example uses to decode the audio while it is generated, and
    /// with how undecided the talker was about its first code, in nats, see [`undecided`]. It
    /// says what comes next, see [`Next`]. [`Next::Stop`] is how a caller streaming to a
    /// listener who has gone away stops paying for the rest of the utterance, [`Next::Back`] and
    /// [`Next::Take`] how one gets out of a reading that went wrong. There is no other way out
    /// of the loop — it runs until the end of speech token or `max_new_tokens`, tens of seconds
    /// of work for a long text.
    pub fn generate_with_callback(
        &mut self,
        prompt: &Prompt,
        config: &GenerationConfig,
        mut on_frame: impl FnMut(&[u32], f32) -> Next,
    ) -> Result<Vec<Vec<u32>>, String> {
        let (embeds, trailing, tts_pad) = self.build_prompt(prompt)?;
        let eos = self.config.talker_config.codec_eos_token_id;
        let prefix_len = embeds.dims()[1];
        // The draws take their noise from the device's generator.
        self.device.seed(config.seed);
        self.prepare_code_predictor(&config.subtalker_sampling);
        self.prepare_talker(prefix_len, config);
        self.write_generated(&[]);
        // The end of speech token is suppressed for the first few frames, as the reference
        // implementation does through `min_new_tokens`.
        self.write_bias(MIN_NEW_TOKENS == 0);

        let hidden = {
            let step = self.talker_step.as_ref().expect("just prepared");
            let state = &mut *step.state.borrow_mut();
            self.model
                .talker
                .model
                .transformer
                .forward(embeds, 0, &mut state.transformer)
        };
        self.refresh_noise();
        let (drawn, first) = self.model.talker.sample_code0(
            hidden.narrow(1, prefix_len - 1, 1),
            &self.frame.borrow(),
            &config.sampling,
            config.repetition_penalty,
        );
        self.start_frame(drawn, first, config.repetition_penalty);
        let mut frames: Vec<Vec<u32>> = Vec::new();
        while frames.len() < config.max_new_tokens {
            let step = frames.len();
            self.refresh_noise();
            self.predict_codes();
            let more = step + 1 < config.max_new_tokens;
            // The codes are read in stream order, before anything queued after them, and the
            // talker's step for the next frame is queued before the host has them: the step
            // needs only what the frame left on the device, so the device runs it while the
            // codes travel, rather than waiting on the round trip. It is wasted when the frame
            // ends the speech or the caller stops.
            let read = start_read(self.frame.borrow().codes.clone());
            if more {
                let acc = self.frame.borrow().acc.clone();
                self.advance_talker(acc, step, prefix_len, (&trailing, &tts_pad), config);
            }
            let mut frame = finish_read(read);
            #[allow(clippy::cast_precision_loss)]
            let undecided = frame.pop().unwrap_or_default() as f32 / 1000.;
            if frame[0] == eos {
                break;
            }
            let next = on_frame(&frame, undecided);
            frames.push(frame);
            match next {
                Next::Go if more => {}
                Next::Go | Next::Stop => break,
                Next::Back(kept) => {
                    frames.truncate(kept.max(1));
                    self.resume_after(&frames, prefix_len, (&trailing, &tts_pad), config)?;
                }
                Next::Take(taken) => {
                    // The cache holds what other frames left there, up to the last one.
                    for (step, frame) in taken.iter().enumerate().take(taken.len() - 1) {
                        let acc = self.frames_embed(frame)?;
                        self.advance_talker(acc, step, prefix_len, (&trailing, &tts_pad), config);
                    }
                    frames = taken;
                    self.resume_after(&frames, prefix_len, (&trailing, &tts_pad), config)?;
                }
            }
        }
        Ok(frames)
    }

    /// Queues the talker's step after the last of `frames` again, as if none had followed it. The
    /// noise is drawn on from where it is, so what comes next is another reading.
    ///
    /// The cache keeps what the frames taken back left in it: a step sees no further than its
    /// own position, and each position is written again before a step reaches it.
    fn resume_after(
        &mut self,
        frames: &[Vec<u32>],
        prefix_len: usize,
        text: (&Tensor<3>, &Tensor<3>),
        config: &GenerationConfig,
    ) -> Result<(), String> {
        let last = frames.last().ok_or("no frame to resume after")?;
        let generated: Vec<u32> = frames.iter().map(|frame| frame[0]).collect();
        self.write_generated(&generated);
        self.write_bias(frames.len() >= MIN_NEW_TOKENS);
        self.refresh_noise();
        let acc = self.frames_embed(last)?;
        self.advance_talker(acc, frames.len() - 1, prefix_len, text, config);
        Ok(())
    }

    /// Queues the talker's step after frame `step`, which samples the first code of the next
    /// frame: its input is `acc`, the sum of the frame's embeddings, and the next text token if
    /// any, the padding embedding otherwise.
    fn advance_talker(
        &mut self,
        acc: Tensor<3>,
        step: usize,
        prefix_len: usize,
        (trailing, tts_pad): (&Tensor<3>, &Tensor<3>),
        config: &GenerationConfig,
    ) {
        if step + 1 == MIN_NEW_TOKENS {
            self.write_bias(true);
        }
        let text = if step < trailing.dims()[1] {
            trailing.clone().narrow(1, step, 1)
        } else {
            tts_pad.clone()
        };
        self.talker_step(acc + text, prefix_len + step, config);
    }

    /// Runs the talker's prefix pass over `rows` positions of zeros, into a cache sized as a
    /// prompt of that length sizes it, and waits for it.
    ///
    /// The prefix pass takes its shapes from the length of the prompt, and that length depends
    /// on more than the text: a description, a cloned voice's reference, the language. A
    /// warm-up runs this at the lengths a prompt can reach rather than building prompts that
    /// happen to reach them; the values do not matter to what gets compiled and tuned.
    pub fn warm_up_prefix(&mut self, rows: usize, config: &GenerationConfig) {
        self.prepare_talker(rows, config);
        let hidden_size = self.config.talker_config.hidden_size;
        let embeds = Tensor::<3>::zeros([1, rows, hidden_size], (&self.device, self.dtype));
        let step = self.talker_step.as_ref().expect("just prepared");
        let hidden = self.model.talker.model.transformer.forward(
            embeds,
            0,
            &mut step.state.borrow_mut().transformer,
        );
        let _ = hidden.narrow(1, rows - 1, 1).into_data();
    }

    /// Leaves the talker its first `layers` layers, and so caches for no more than those, until
    /// [`Self::restore_talker`] is given what this returns. A warm-up builds the kernels of a
    /// size whose whole cache it would rather not hold this way: every layer runs the same
    /// ones, at the same shapes. What it generates means nothing, so nothing in it ends a
    /// generation.
    pub fn shorten_talker(&mut self, layers: usize) -> WholeTalker {
        self.release_talker();
        let transformer = &mut self.model.talker.model.transformer;
        let first = transformer.first_layers(layers);
        let count = &mut self.config.talker_config.num_hidden_layers;
        WholeTalker {
            transformer: std::mem::replace(transformer, first),
            layers: std::mem::replace(count, layers.min(*count)),
            endless: std::mem::replace(&mut self.endless, true),
        }
    }

    /// Puts back the layers [`Self::shorten_talker`] took, with no step and no cache yet.
    pub fn restore_talker(&mut self, whole: WholeTalker) {
        self.release_talker();
        self.model.talker.model.transformer = whole.transformer;
        self.config.talker_config.num_hidden_layers = whole.layers;
        self.endless = whole.endless;
    }

    /// Drops the talker's step and its cache, for the next generation to size them from its
    /// own prompt: a warm-up's [`GenerationConfig::min_capacity`] is not kept for a request.
    pub fn release_talker(&mut self) {
        if self.talker_step.take().is_some() {
            self.device.memory_cleanup();
        }
    }

    /// The dtype the talker runs in.
    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

/// Starts reading the codes of the frame just generated, the one round trip of a frame, now, in
/// stream order: an ordinary read copies the bytes only once they are first looked at, after
/// whatever was queued meanwhile, the next talker step included, which overwrites them.
fn start_read(
    codes: Tensor<1, Int>,
) -> impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>> {
    // Eager reads are what a backend serving an async runtime does.
    eager_reads(|| codes.into_data_async())
}

/// Held while [`eager_reads`] has every read of the process declared eager: the kind is one
/// process-wide switch, so two threads flipping it at once would interleave, one's restore
/// ending the other's eager read early or leaving every read eager for good.
static EAGER_READS: Mutex<()> = Mutex::new(());

/// Runs `read` with the reads it starts declared eager, then puts back the kind it found, on a
/// panic too.
///
/// A per-read way to ask for an eager read in Burn, an option on `into_data_async` or a method
/// of its own, would replace this flip of a global.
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

/// The codes [`start_read`] was started on.
fn finish_read(
    read: impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>>,
) -> Vec<u32> {
    burn::tensor::read_sync(read)
        .expect("the device reads back the codes of a frame")
        .iter::<i64>()
        .map(|code| code as u32)
        .collect()
}

fn ids_tensor(ids: &[u32], device: &Device) -> Tensor<2, Int> {
    let len = ids.len();
    let ids: Vec<i64> = ids.iter().map(|&id| id as i64).collect();
    Tensor::<2, Int>::from_data(TensorData::new(ids, [1, len]), device)
}

/// Maps the names of the checkpoint onto the module tree above: the two stacks that hold their
/// layers next to an embedding table move, and the speaker encoder's first block, a plain
/// convolution where the others are SE-Res2Net blocks, leaves their list.
fn remapper(cfg: &Config) -> Result<KeyRemapper, String> {
    let mut patterns = vec![
        (
            r"^talker\.model\.(layers|norm)\.".to_string(),
            "talker.model.transformer.$1.".to_string(),
        ),
        (
            r"^talker\.code_predictor\.model\.(layers|norm)\.".to_string(),
            "talker.code_predictor.model.transformer.$1.".to_string(),
        ),
        (
            r"^speaker_encoder\.blocks\.0\.".to_string(),
            "speaker_encoder.first.".to_string(),
        ),
    ];
    if let Some(sc) = &cfg.speaker_encoder_config {
        // Each pattern is applied once, in this order, so the shifts do not chain.
        for i in 1..sc.enc_channels.len().saturating_sub(1) {
            patterns.push((
                format!(r"^speaker_encoder\.blocks\.{i}\."),
                format!("speaker_encoder.blocks.{}.", i - 1),
            ));
        }
    }
    KeyRemapper::from_patterns(patterns).map_err(|err| format!("invalid remapping: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{bf16, f16};

    /// Writes a checkpoint holding a tensor and, after it, a text embedding of `table`'s
    /// rows in bf16.
    fn checkpoint(path: &Path, table: &[[f32; 2]]) {
        let table: Vec<u8> = table
            .iter()
            .flatten()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "talker.codec_head.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "talker.model.text_embedding.weight": {
                "dtype": "BF16",
                "shape": [table.len() / 4, 2],
                "data_offsets": [8, 8 + table.len()],
            },
        })
        .to_string();
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&[0; 8]);
        file.extend_from_slice(&table);
        std::fs::write(path, file).unwrap();
    }

    /// The rows come out of the file as the load would have uploaded the table: bf16 widened
    /// to f32 exactly, and narrowed to f16 as `HalfCast` does, a subnormal included.
    #[test]
    fn the_text_table_reads_the_rows_the_load_would_have_uploaded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let rows = [[1.0, -2.0], [0.333, 3e-6], [-1e4, 0.1]];
        checkpoint(&path, &rows);
        let table = TextTable::open(&path, 3, 2).unwrap();
        assert_eq!(table.bytes(), 12);

        let ids = [2, 0, 2, 1];
        let want: Vec<bf16> = ids
            .iter()
            .flat_map(|&id| rows[id as usize].map(bf16::from_f32))
            .collect();
        let f32s = table.rows(&ids, DType::F32).unwrap();
        assert_eq!(f32s.shape().as_slice(), [1, 4, 2]);
        let wide: Vec<f32> = want.iter().map(|v| v.to_f32()).collect();
        assert_eq!(f32s.as_slice::<f32>().unwrap(), wide);

        let halves = table.rows(&ids, DType::F16).unwrap();
        let cast = crate::qwen3::bf16_to_f16(&TensorData::new(want, [1, 4, 2]));
        assert_eq!(
            halves.as_slice::<f16>().unwrap(),
            cast.as_slice::<f16>().unwrap()
        );
    }

    #[test]
    fn the_text_table_refuses_a_shape_or_token_it_does_not_hold() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        checkpoint(&path, &[[1.0, 2.0], [3.0, 4.0]]);
        let err = TextTable::open(&path, 3, 2).err().unwrap();
        assert!(err.contains("[2, 2]"), "{err}");
        let table = TextTable::open(&path, 2, 2).unwrap();
        let err = table.rows(&[0, 2], DType::F32).unwrap_err();
        assert!(err.contains("token 2"), "{err}");
    }

    /// A zeroed table reads no file, and gives the rows a loaded one would in shape and dtype,
    /// every value zero. It refuses the tokens a loaded one would.
    #[test]
    fn a_zeroed_text_table_gives_zero_rows_of_the_loaded_shape() {
        let table = TextTable::zeroed(3, 2, DType::BF16);
        let rows = table.rows(&[2, 0, 1], DType::F16).unwrap();
        assert_eq!(rows.shape().as_slice(), [1, 3, 2]);
        assert!(
            rows.as_slice::<f16>()
                .unwrap()
                .iter()
                .all(|v| *v == f16::ZERO)
        );
        let err = table.rows(&[3], DType::F16).unwrap_err();
        assert!(err.contains("token 3"), "{err}");
    }

    /// Evaluation only, not for the patch: the speaker embedding of every 24 kHz mono s16 WAV
    /// listed in `QWEN_TTS_SIM_LIST`, by the Base checkpoint in `QWEN_TTS_SIM_MODEL`, one JSON
    /// line a file into `QWEN_TTS_SIM_OUT`.
    #[test]
    #[ignore = "evaluation tool"]
    fn speaker_embeddings_of_wavs() {
        use std::io::Write;
        let (Ok(model), Ok(list), Ok(out)) = (
            std::env::var("QWEN_TTS_SIM_MODEL"),
            std::env::var("QWEN_TTS_SIM_LIST"),
            std::env::var("QWEN_TTS_SIM_OUT"),
        ) else {
            eprintln!("QWEN_TTS_SIM_MODEL, QWEN_TTS_SIM_LIST and QWEN_TTS_SIM_OUT are not set");
            return;
        };
        let dir = std::path::Path::new(&model);
        let cfg: Config =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let device = crate::qwen3::test_device();
        let read = Arc::new(AtomicU64::new(0));
        let tts = Qwen3Tts::load(
            &cfg,
            &dir.join("model.safetensors"),
            DType::F32,
            &device,
            &read,
            None,
        )
        .unwrap();
        let mut out = std::fs::File::create(out).unwrap();
        for path in std::fs::read_to_string(list).unwrap().lines() {
            let bytes = std::fs::read(path).unwrap();
            // The data chunk of a canonical PCM WAV.
            let mut at = 12;
            let mut samples = Vec::new();
            while at + 8 <= bytes.len() {
                let id = &bytes[at..at + 4];
                let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
                if id == b"data" {
                    samples = bytes[at + 8..(at + 8 + len).min(bytes.len())]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.)
                        .collect();
                    break;
                }
                at += 8 + len + (len & 1);
            }
            let embedding: Vec<f32> = tts
                .speaker_embedding(&samples)
                .unwrap()
                .into_data()
                .convert::<f32>()
                .try_into_vec()
                .unwrap();
            writeln!(
                out,
                "{}",
                serde_json::json!({"path": path, "embedding": embedding})
            )
            .unwrap();
        }
    }

    /// A checkpoint published as GGUF (`QWEN_TTS_TEST_GGUF_DIR`, a model directory with the
    /// two files) holds the weights of its safetensors (`QWEN_TTS_TEST_SAFETENSORS_DIR`), on
    /// the CPU, where both load dense: the codec embeddings exactly, since both are the bf16
    /// checkpoint's; the text rows within what quantizing the folded table to `Q4_K` costs.
    #[test]
    #[ignore = "needs a checkpoint as safetensors and as GGUF"]
    fn a_gguf_checkpoint_holds_its_safetensors_weights() {
        let var = |name: &str| std::env::var(name).map(PathBuf::from).ok();
        let (Some(st), Some(gg)) = (
            var("QWEN_TTS_TEST_SAFETENSORS_DIR"),
            var("QWEN_TTS_TEST_GGUF_DIR"),
        ) else {
            panic!("QWEN_TTS_TEST_SAFETENSORS_DIR and QWEN_TTS_TEST_GGUF_DIR are not set");
        };
        let device = crate::qwen3::test_device();
        let config: Config =
            serde_json::from_slice(&std::fs::read(st.join("config.json")).unwrap()).unwrap();
        let codec: crate::qwen3::config::SpeechTokenizerConfig = serde_json::from_slice(
            &std::fs::read(st.join("speech_tokenizer/config.json")).unwrap(),
        )
        .unwrap();
        let read = Arc::new(AtomicU64::new(0));
        let dtype = DType::F32;
        let from_st = Qwen3Tts::load_as(
            &config,
            &st.join("model.safetensors"),
            dtype,
            &device,
            &read,
            (Precision::DENSE, None),
            Kernels::Fused,
        )
        .unwrap();
        let files = crate::qwen3::gguf::files_in(&gg).unwrap();
        let source = Arc::new(
            crate::qwen3::gguf::GgufCheckpoint::open(&files, &config, &codec, &read).unwrap(),
        );
        let from_gguf = Qwen3Tts::load_gguf(&config, &source, dtype, &device, &read).unwrap();

        let values = |t: Tensor<3>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let tc = &config.talker_config;
        let ids: Vec<u32> = (0..tc.vocab_size as u32).step_by(7).collect();
        assert_eq!(
            values(from_st.codec_embed(&ids)),
            values(from_gguf.codec_embed(&ids)),
            "the talker's codec embedding"
        );
        let groups = tc.num_code_groups;
        let codes: Vec<u32> = (0..4 * groups as u32).map(|i| (i * 131) % 2048).collect();
        assert_eq!(
            values(from_st.frames_embed(&codes).unwrap()),
            values(from_gguf.frames_embed(&codes).unwrap()),
            "the code predictor's codec embeddings"
        );
        // "Hello, world." and a few tokens from all over the vocabulary.
        let text: Vec<u32> = [
            9707, 11, 1879, 13, 151_644, 151_645, 77_091, 198, 100_000, 3,
        ]
        .into_iter()
        .filter(|&id| (id as usize) < tc.text_vocab_size)
        .collect();
        let (a, b) = (
            values(from_st.text_embed(&text).unwrap()),
            values(from_gguf.text_embed(&text).unwrap()),
        );
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let diff: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
        let relative = norm(&diff) / norm(&a);
        // About 0.09 for the 1.7B CustomVoice file: Q4_K's error on the folded rows. A row
        // mapped wrongly would be as far as the rows themselves, about 1.4.
        eprintln!("text rows: relative error {relative:.4}");
        assert!(relative < 0.12, "the text rows are {relative} apart");

        // A Base checkpoint's speaker encoder: the bf16 weights of the safetensors, so the
        // same embedding of a reference recording (`QWEN_TTS_TEST_REFERENCE`).
        if from_st.has_speaker_encoder() {
            assert!(from_gguf.has_speaker_encoder());
            let pcm = crate::qwen3::test_reference();
            let embed = |tts: &Qwen3Tts| {
                tts.speaker_embedding(&pcm)
                    .unwrap()
                    .into_data()
                    .convert::<f32>()
                    .try_into_vec::<f32>()
                    .unwrap()
            };
            let (a, b) = (embed(&from_st), embed(&from_gguf));
            let dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let cosine = dot / (norm(&a) * norm(&b));
            let diff: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
            eprintln!(
                "speaker embedding: cosine {cosine:.6}, relative error {:.2e}",
                norm(&diff) / norm(&a)
            );
            assert!(
                cosine > 0.9999,
                "the speaker embeddings' cosine is {cosine}"
            );
        }
    }
}
