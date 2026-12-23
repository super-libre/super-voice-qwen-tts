// SPDX-License-Identifier: GPL-3.0-only
//! A checkpoint published as llama.cpp GGUF files: the talker as one file
//! (`qwen3tts`, `Q4_K_M`) and the code predictor and the codec's decoder as
//! its `mmproj` (`clip`, projector `qwen3tts_gen`).
//!
//! The talker's matrices are taken as the file's blocks, as the file places
//! them: llama.cpp's `Q4_K_M` is the placement this backend's default makes,
//! the value and down projections of the `use_more_bits` layers and the codec
//! head in `Q6_K`, the rest in `Q4_K`. The `mmproj` holds the code predictor in
//! bf16 (its down projections in f32), so its matrices are quantized as they
//! are read, to the kinds the safetensors path gives them; that takes under a
//! second, and keeps the code predictor's fifteen passes a frame as cheap as
//! they are from safetensors. Every other tensor is dequantized into the type
//! its model computes in and applied by the store under the checkpoint's own
//! names, so the module tree and its remapping are the safetensors path's.
//!
//! llama.cpp's converter (`conversion/qwen3tts.py`) changes some tensors on the
//! way, which this undoes or follows:
//!
//! - the text embedding and the text projection after it are folded into one
//!   table, the projected rows, which `token_embd` holds in `Q4_K` ahead of the
//!   codec embedding's rows. Only a prompt reads the text rows, a few hundred
//!   a request, so they are read from the file as they are needed
//!   ([`TextRows`]) and the talker has no text projection. The codec rows are
//!   taken from the `mmproj`'s bf16 copy of the codec embedding
//!   (`a.gen.code.out_embd`) instead, as the safetensors hold it;
//! - the code predictor's fifteen embeddings and heads are stacked into one
//!   tensor each, read back one slice at a time;
//! - the codec's codebooks are written divided out (the checkpoint keeps the
//!   sums of an exponential moving average and their counts), so they are
//!   applied with counts of one;
//! - the codec's input and output projections of the quantizer lose the
//!   trailing dimension of their one-wide convolutions, put back here;
//! - the codec's `SnakeBeta` activations are written as `exp(alpha)` and
//!   `1 / (exp(beta) + 1e-9)`, which are turned back into `alpha` and `beta`.
//!
//!
//! A Base checkpoint clones voices, so its `mmproj` also has to hold the
//! speaker encoder (`a.conv1d.0`, `a.blk.N.*`, `a.conv_out`, `a.asp_*`,
//! `mm.a.fc`, the names llama.cpp gives it, in bf16) and the codec's encoder,
//! which turns a reference recording into codes (`a.seanet.*`,
//! `a.downsample.conv`, `a.gen.enc.*`: the SEANet stack, the downsampling
//! convolution, the transformer and the quantizer's input projections and
//! codebooks). llama.cpp's converter writes the codec's encoder since about
//! 2026-12 only; a Base `mmproj` without it, such as ggml-org's, is refused.
//! Its convolutions are f32 and its codebooks are divided out, as the
//! decoder's; its transformer's matrices are f16.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use burn::prelude::Device;
use burn::tensor::{DType, Shape, TensorData, bf16, f16};
use burn_kquant::gguf::{Dense, GgmlType, Gguf, RowOrder, TensorInfo, dequantize};
use burn_store::burn_pack::Error as PackError;
use burn_store::{StoreTensor, bridge};

use crate::qwen3::config::{
    Config, DecoderConfig, EncoderConfig, SpeakerEncoderConfig, SpeechTokenizerConfig,
};
use crate::qwen3::kquant::BlockSource;
use crate::qwen3::quantization::{Precision, quantize};

/// The name of the talker's table of projected text rows and codec rows.
const TOKEN_EMBD: &str = "token_embd.weight";

/// Whether `files` are GGUF files, which [`GgufCheckpoint`] reads, rather than safetensors.
pub fn is_gguf(files: &[PathBuf]) -> bool {
    !files.is_empty()
        && files
            .iter()
            .all(|f| f.extension().is_some_and(|e| e == "gguf"))
}

/// How a tensor of the checkpoint is made from one of the files.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    /// The file's tensor as it is.
    Whole,
    /// One slice of a stacked tensor: its outermost index `.0`.
    Slice(usize),
    /// The file's tensor with a trailing dimension of 1, a one-wide convolution's.
    Unsqueeze,
    /// `ln` of the file's values: a `SnakeBeta`'s `alpha`, written as `exp(alpha)`.
    Log,
    /// `ln(1 / v - 1e-9)` of the file's values `v`: a `SnakeBeta`'s `beta`, written as
    /// `1 / (exp(beta) + 1e-9)`.
    LogInverse,
    /// Ones, one per row of the file's codebook (of its slice `.0`, for a stacked one): the
    /// counts a codebook written divided out is applied with.
    Counts(Option<usize>),
}

impl Part {
    /// The checkpoint's shape of a tensor made this way from one of `file` shape.
    fn shape(self, file: &[usize]) -> Vec<usize> {
        match self {
            Self::Whole | Self::Log | Self::LogInverse => file.to_vec(),
            Self::Slice(_) => file[1..].to_vec(),
            Self::Unsqueeze => [file, &[1]].concat(),
            Self::Counts(None) => vec![file[0]],
            Self::Counts(Some(_)) => vec![file[1]],
        }
    }
}

/// One tensor of the checkpoint: its name, the file's tensor it comes from and how.
#[derive(Debug, Clone, PartialEq)]
struct Entry {
    name: String,
    gguf: String,
    part: Part,
}

impl Entry {
    fn new(name: impl Into<String>, gguf: impl Into<String>, part: Part) -> Self {
        Self {
            name: name.into(),
            gguf: gguf.into(),
            part,
        }
    }
}

/// The talker's tensors of a layer, by the checkpoint's name and the talker file's.
const TALKER_LAYER: [(&str, &str); 11] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// The same for the code predictor's layers, in the `mmproj` (`a.gen.code.blk.N.`).
const CODE_PREDICTOR_LAYER: [(&str, &str); 11] = [
    ("input_layernorm.weight", "ln1.weight"),
    ("post_attention_layernorm.weight", "ln2.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_out.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// The same for the layers of the codec decoder's transformer (`a.gen.wav.tfm.blk.N.`).
const DECODER_LAYER: [(&str, &str); 11] = [
    ("input_layernorm.weight", "ln1.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_out.weight"),
    ("self_attn_layer_scale.scale", "ls1.weight"),
    ("post_attention_layernorm.weight", "ln2.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp_layer_scale.scale", "ls2.weight"),
];

/// Every tensor of the talker and the code predictor but the text table, for `cfg`.
/// `projects` says whether the code predictor has an input projection (the 1.7B models, whose
/// talker is wider than it).
fn talker_entries(cfg: &Config, projects: bool) -> Vec<Entry> {
    let tc = &cfg.talker_config;
    let cp = &tc.code_predictor_config;
    let mut entries = vec![
        Entry::new(
            "talker.model.norm.weight",
            "output_norm.weight",
            Part::Whole,
        ),
        Entry::new("talker.codec_head.weight", "output.weight", Part::Whole),
        Entry::new(
            "talker.model.codec_embedding.weight",
            "a.gen.code.out_embd.weight",
            Part::Whole,
        ),
        Entry::new(
            "talker.code_predictor.model.norm.weight",
            "a.gen.code.output_norm.weight",
            Part::Whole,
        ),
    ];
    for layer in 0..tc.num_hidden_layers {
        for (name, gguf) in TALKER_LAYER {
            entries.push(Entry::new(
                format!("talker.model.layers.{layer}.{name}"),
                format!("blk.{layer}.{gguf}"),
                Part::Whole,
            ));
        }
    }
    for layer in 0..cp.num_hidden_layers {
        for (name, gguf) in CODE_PREDICTOR_LAYER {
            entries.push(Entry::new(
                format!("talker.code_predictor.model.layers.{layer}.{name}"),
                format!("a.gen.code.blk.{layer}.{gguf}"),
                Part::Whole,
            ));
        }
    }
    for group in 0..cp.num_code_groups - 1 {
        entries.push(Entry::new(
            format!("talker.code_predictor.model.codec_embedding.{group}.weight"),
            "a.gen.code.embd.weight",
            Part::Slice(group),
        ));
        entries.push(Entry::new(
            format!("talker.code_predictor.lm_head.{group}.weight"),
            "a.gen.code.head.weight",
            Part::Slice(group),
        ));
    }
    if projects {
        for suffix in ["weight", "bias"] {
            entries.push(Entry::new(
                format!("talker.code_predictor.small_to_mtp_projection.{suffix}"),
                format!("a.gen.code.proj_in.{suffix}"),
                Part::Whole,
            ));
        }
    }
    entries
}

/// Every tensor of the codec's decoder, for `cfg`, under the names of
/// `speech_tokenizer/model.safetensors`. `rest` is the number of codebooks after the first.
fn decoder_entries(cfg: &DecoderConfig, rest: usize) -> Vec<Entry> {
    let mut entries = Vec::new();
    let quantizer = "decoder.quantizer";
    for (half, gguf) in [("rvq_first", "first"), ("rvq_rest", "rest")] {
        entries.push(Entry::new(
            format!("{quantizer}.{half}.input_proj.weight"),
            format!("a.gen.wav.quant.{gguf}.in_proj.weight"),
            Part::Unsqueeze,
        ));
        entries.push(Entry::new(
            format!("{quantizer}.{half}.output_proj.weight"),
            format!("a.gen.wav.quant.{gguf}.out_proj.weight"),
            Part::Unsqueeze,
        ));
    }
    let codebook =
        |half: &str, layer: usize| format!("{quantizer}.{half}.vq.layers.{layer}._codebook");
    let first = "a.gen.wav.quant.first.codebook.weight";
    entries.push(Entry::new(
        format!("{}.embedding_sum", codebook("rvq_first", 0)),
        first,
        Part::Whole,
    ));
    entries.push(Entry::new(
        format!("{}.cluster_usage", codebook("rvq_first", 0)),
        first,
        Part::Counts(None),
    ));
    let rest_books = "a.gen.wav.quant.rest.codebook.weight";
    for layer in 0..rest {
        entries.push(Entry::new(
            format!("{}.embedding_sum", codebook("rvq_rest", layer)),
            rest_books,
            Part::Slice(layer),
        ));
        entries.push(Entry::new(
            format!("{}.cluster_usage", codebook("rvq_rest", layer)),
            rest_books,
            Part::Counts(Some(layer)),
        ));
    }
    for suffix in ["weight", "bias"] {
        entries.push(Entry::new(
            format!("decoder.pre_conv.conv.{suffix}"),
            format!("a.gen.wav.pre_conv.{suffix}"),
            Part::Whole,
        ));
        entries.push(Entry::new(
            format!("decoder.pre_transformer.input_proj.{suffix}"),
            format!("a.gen.wav.tfm.in_proj.{suffix}"),
            Part::Whole,
        ));
        entries.push(Entry::new(
            format!("decoder.pre_transformer.output_proj.{suffix}"),
            format!("a.gen.wav.tfm.out_proj.{suffix}"),
            Part::Whole,
        ));
    }
    entries.push(Entry::new(
        "decoder.pre_transformer.norm.weight",
        "a.gen.wav.tfm.output_norm.weight",
        Part::Whole,
    ));
    for layer in 0..cfg.num_hidden_layers {
        for (name, gguf) in DECODER_LAYER {
            entries.push(Entry::new(
                format!("decoder.pre_transformer.layers.{layer}.{name}"),
                format!("a.gen.wav.tfm.blk.{layer}.{gguf}"),
                Part::Whole,
            ));
        }
    }
    for stage in 0..cfg.upsampling_ratios.len() {
        let gguf = |t: &str| format!("a.gen.wav.up.blk.{stage}.{t}");
        let name = |t: &str| format!("decoder.upsample.{stage}.{t}");
        for suffix in ["weight", "bias"] {
            for (ours, theirs) in [
                ("0.conv", "conv"),
                ("1.dwconv.conv", "dwconv"),
                ("1.norm", "norm"),
                ("1.pwconv1", "pw1"),
                ("1.pwconv2", "pw2"),
            ] {
                entries.push(Entry::new(
                    name(&format!("{ours}.{suffix}")),
                    gguf(&format!("{theirs}.{suffix}")),
                    Part::Whole,
                ));
            }
        }
        entries.push(Entry::new(name("1.gamma"), gguf("gamma"), Part::Whole));
    }
    let snake = |entries: &mut Vec<Entry>, name: String, gguf: String| {
        entries.push(Entry::new(
            format!("{name}.alpha"),
            format!("{gguf}.alpha"),
            Part::Log,
        ));
        entries.push(Entry::new(
            format!("{name}.beta"),
            format!("{gguf}.beta"),
            Part::LogInverse,
        ));
    };
    let conv = |entries: &mut Vec<Entry>, name: String, gguf: String| {
        for suffix in ["weight", "bias"] {
            entries.push(Entry::new(
                format!("{name}.{suffix}"),
                format!("{gguf}.{suffix}"),
                Part::Whole,
            ));
        }
    };
    conv(
        &mut entries,
        "decoder.decoder.0.conv".into(),
        "a.gen.wav.dac.entry".into(),
    );
    let blocks = cfg.upsample_rates.len();
    for block in 0..blocks {
        let name = format!("decoder.decoder.{}.block", block + 1);
        let gguf = format!("a.gen.wav.dac.blk.{block}");
        snake(&mut entries, format!("{name}.0"), format!("{gguf}.snake"));
        conv(
            &mut entries,
            format!("{name}.1.conv"),
            format!("{gguf}.conv"),
        );
        for unit in 0..3 {
            let (name, gguf) = (format!("{name}.{}", unit + 2), format!("{gguf}.res.{unit}"));
            snake(&mut entries, format!("{name}.act1"), format!("{gguf}.act1"));
            conv(
                &mut entries,
                format!("{name}.conv1.conv"),
                format!("{gguf}.conv1"),
            );
            snake(&mut entries, format!("{name}.act2"), format!("{gguf}.act2"));
            conv(
                &mut entries,
                format!("{name}.conv2.conv"),
                format!("{gguf}.conv2"),
            );
        }
    }
    snake(
        &mut entries,
        format!("decoder.decoder.{}", blocks + 1),
        "a.gen.wav.dac.post_snake".into(),
    );
    conv(
        &mut entries,
        format!("decoder.decoder.{}.conv", blocks + 2),
        "a.gen.wav.dac.post_conv".into(),
    );
    entries
}

/// Every tensor of a Base checkpoint's speaker encoder, for `cfg`, under the names of its
/// `model.safetensors` (before [`crate::qwen3::model`]'s remapping): the first TDNN block, the
/// SE-Res2Net blocks, the feature aggregation, the attentive pooling and the projection.
fn speaker_encoder_entries(cfg: &SpeakerEncoderConfig) -> Vec<Entry> {
    let mut entries = Vec::new();
    let mut conv = |name: String, gguf: String| {
        for suffix in ["weight", "bias"] {
            entries.push(Entry::new(
                format!("speaker_encoder.{name}.{suffix}"),
                format!("{gguf}.{suffix}"),
                Part::Whole,
            ));
        }
    };
    let n = cfg.enc_channels.len();
    conv("blocks.0.conv".into(), "a.conv1d.0".into());
    for block in 1..n.saturating_sub(1) {
        let name = |t: &str| format!("blocks.{block}.{t}");
        let gguf = |t: &str| format!("a.blk.{block}.{t}");
        conv(name("tdnn1.conv"), gguf("conv_pw1"));
        conv(name("tdnn2.conv"), gguf("conv_pw2"));
        conv(name("se_block.conv1"), gguf("se_conv1"));
        conv(name("se_block.conv2"), gguf("se_conv2"));
        for branch in 0..cfg.enc_res2net_scale.saturating_sub(1) {
            conv(
                name(&format!("res2net_block.blocks.{branch}.conv")),
                gguf(&format!("res2.{branch}")),
            );
        }
    }
    conv("mfa.conv".into(), "a.conv_out".into());
    conv("asp.tdnn.conv".into(), "a.asp_tdnn".into());
    conv("asp.conv".into(), "a.asp_attn".into());
    conv("fc".into(), "mm.a.fc".into());
    entries
}

/// Every tensor of the codec's encoder, for `cfg`, under the names of
/// `speech_tokenizer/model.safetensors`. `rest` is the number of acoustic codebooks the file
/// holds, the ones after the semantic one.
///
/// The SEANet stack is one `nn.Sequential` in the checkpoint, one residual unit, an ELU and a
/// strided convolution per stage between a first and a last convolution, which is all the
/// converter writes (`a.seanet.blk.N.res_conv1`, `res_conv2` and `scale_conv`).
fn encoder_entries(cfg: &EncoderConfig, rest: usize) -> Vec<Entry> {
    let mut entries = Vec::new();
    let mut both = |name: String, gguf: String| {
        for suffix in ["weight", "bias"] {
            entries.push(Entry::new(
                format!("{name}.{suffix}"),
                format!("{gguf}.{suffix}"),
                Part::Whole,
            ));
        }
    };
    let seanet = |index: usize| format!("encoder.encoder.layers.{index}");
    let stages = cfg.upsampling_ratios.len();
    both(format!("{}.conv", seanet(0)), "a.seanet.conv_in".into());
    for stage in 0..stages {
        let gguf = |t: &str| format!("a.seanet.blk.{stage}.{t}");
        both(
            format!("{}.block.1.conv", seanet(3 * stage + 1)),
            gguf("res_conv1"),
        );
        both(
            format!("{}.block.3.conv", seanet(3 * stage + 1)),
            gguf("res_conv2"),
        );
        both(
            format!("{}.conv", seanet(3 * stage + 3)),
            gguf("scale_conv"),
        );
    }
    both(
        format!("{}.conv", seanet(3 * stages + 2)),
        "a.seanet.conv_out".into(),
    );
    entries.push(Entry::new(
        "encoder.downsample.conv.weight",
        "a.downsample.conv.weight",
        Part::Whole,
    ));
    for layer in 0..cfg.num_hidden_layers {
        let name = |t: &str| format!("encoder.encoder_transformer.layers.{layer}.{t}");
        let gguf = |t: &str| format!("a.gen.enc.tfm.blk.{layer}.{t}");
        for (ours, theirs) in [
            ("input_layernorm.weight", "ln1.weight"),
            ("input_layernorm.bias", "ln1.bias"),
            ("self_attn.q_proj.weight", "attn_q.weight"),
            ("self_attn.k_proj.weight", "attn_k.weight"),
            ("self_attn.v_proj.weight", "attn_v.weight"),
            ("self_attn.o_proj.weight", "attn_out.weight"),
            ("self_attn_layer_scale.scale", "ls1.weight"),
            ("post_attention_layernorm.weight", "ln2.weight"),
            ("post_attention_layernorm.bias", "ln2.bias"),
            ("mlp.fc1.weight", "ffn_up.weight"),
            ("mlp.fc2.weight", "ffn_down.weight"),
            ("mlp_layer_scale.scale", "ls2.weight"),
        ] {
            entries.push(Entry::new(name(ours), gguf(theirs), Part::Whole));
        }
    }
    let quantizer = "encoder.quantizer";
    let codebook = |half: &str, layer: usize| format!("{quantizer}.{half}.layers.{layer}.codebook");
    let semantic = "semantic_residual_vector_quantizer";
    let acoustic = "acoustic_residual_vector_quantizer";
    for (half, gguf) in [(semantic, "first"), (acoustic, "rest")] {
        entries.push(Entry::new(
            format!("{quantizer}.{half}.input_proj.weight"),
            format!("a.gen.enc.quant.{gguf}.in_proj.weight"),
            Part::Unsqueeze,
        ));
    }
    let first = "a.gen.enc.quant.first.codebook.weight";
    entries.push(Entry::new(
        format!("{}.embed_sum", codebook(semantic, 0)),
        first,
        Part::Whole,
    ));
    entries.push(Entry::new(
        format!("{}.cluster_usage", codebook(semantic, 0)),
        first,
        Part::Counts(None),
    ));
    let rest_books = "a.gen.enc.quant.rest.codebook.weight";
    for layer in 0..rest {
        entries.push(Entry::new(
            format!("{}.embed_sum", codebook(acoustic, layer)),
            rest_books,
            Part::Slice(layer),
        ));
        entries.push(Entry::new(
            format!("{}.cluster_usage", codebook(acoustic, layer)),
            rest_books,
            Part::Counts(Some(layer)),
        ));
    }
    entries
}

/// Why a Base checkpoint's files cannot clone a voice, if they cannot: which of the speaker
/// encoder and the codec's encoder `has` (whether the files hold a tensor) finds missing.
fn missing_for_cloning(cfg: &EncoderConfig, has: impl Fn(&str) -> bool) -> Option<String> {
    let mut missing = Vec::new();
    if !has("a.conv1d.0.weight") {
        missing.push("the speaker encoder (a.conv1d.0, a.blk.N.*, mm.a.fc, ...)");
    }
    if !has("a.seanet.conv_in.weight") || !has("a.gen.enc.quant.first.codebook.weight") {
        missing.push("the codec's encoder (a.seanet.*, a.downsample.conv, a.gen.enc.*)");
    }
    if !missing.is_empty() {
        return Some(format!(
            "this Base checkpoint's mmproj lacks {}, which cloning a voice needs. A converter \
             from before llama.cpp wrote the codec's encoder leaves it out, as in ggml-org's \
             Base mmproj; use a newer conversion, such as super-libre's Base GGUFs, or the \
             safetensors",
            missing.join(" and ")
        ));
    }
    if cfg.num_residual_layers != 1 {
        return Some(format!(
            "the codec's encoder has {} residual units a stage, where the GGUF layout has one",
            cfg.num_residual_layers
        ));
    }
    None
}

/// The two files of a Qwen3-TTS checkpoint published as GGUF, read by the checkpoint's names.
pub struct GgufCheckpoint {
    gguf: Gguf,
    /// The talker's and the code predictor's tensors.
    talker: Vec<Entry>,
    /// The codec decoder's.
    decoder: Vec<Entry>,
    /// The codec encoder's, for a Base checkpoint; empty otherwise.
    encoder: Vec<Entry>,
    /// The file's bytes read so far, for a load's progress.
    read: Arc<AtomicU64>,
    /// The first failure to read, which the load reports once the model is built.
    error: Mutex<Option<String>>,
}

impl GgufCheckpoint {
    /// Opens `files`, the talker and its `mmproj` in either order, and checks that they are the
    /// pieces of the checkpoint `cfg` and `codec` describe: for a Base checkpoint, the speaker
    /// encoder and the codec's encoder included.
    ///
    /// # Errors
    /// If a file cannot be read, they are not a Qwen3-TTS talker and `mmproj`, or a tensor the
    /// model needs is missing.
    pub fn open(
        files: &[PathBuf],
        cfg: &Config,
        codec: &SpeechTokenizerConfig,
        read: &Arc<AtomicU64>,
    ) -> Result<Self, String> {
        let gguf = Gguf::open(files).map_err(|e| format!("reading the GGUF files: {e}"))?;
        let text = gguf.text().and_then(|f| f.architecture()).unwrap_or("none");
        if text != "qwen3tts" {
            return Err(format!(
                "the talker's GGUF is of architecture {text}, not qwen3tts as llama.cpp \
                 writes Qwen3-TTS's"
            ));
        }
        let projector = gguf
            .mmproj()
            .and_then(|f| f.get("clip.gen.audio.projector_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("none");
        if projector != "qwen3tts_gen" {
            return Err(format!(
                "no mmproj GGUF with Qwen3-TTS's code predictor and codec (projector \
                 qwen3tts_gen) among the files, found {projector}"
            ));
        }
        let rest = |name: &str| gguf.tensor(name).map_or(0, |t| t.shape[0]);
        let projects = gguf.tensor("a.gen.code.proj_in.weight").is_some();
        let mut talker = talker_entries(cfg, projects);
        let mut encoder = Vec::new();
        if let Some(speaker) = &cfg.speaker_encoder_config {
            let ecfg = &codec.encoder_config;
            if let Some(why) = missing_for_cloning(ecfg, |name| gguf.tensor(name).is_some()) {
                return Err(why);
            }
            talker.extend(speaker_encoder_entries(speaker));
            encoder = encoder_entries(ecfg, rest("a.gen.enc.quant.rest.codebook.weight"));
        }
        let source = Self {
            talker,
            decoder: decoder_entries(
                &codec.decoder_config,
                rest("a.gen.wav.quant.rest.codebook.weight"),
            ),
            encoder,
            gguf,
            read: Arc::clone(read),
            error: Mutex::new(None),
        };
        for entry in source
            .talker
            .iter()
            .chain(&source.decoder)
            .chain(&source.encoder)
        {
            if source.gguf.tensor(&entry.gguf).is_none() {
                return Err(format!(
                    "the GGUF files have no {} (for {})",
                    entry.gguf, entry.name
                ));
            }
        }
        let tc = &cfg.talker_config;
        let table = source
            .gguf
            .tensor(TOKEN_EMBD)
            .ok_or("no token_embd.weight")?;
        if table.shape != [tc.text_vocab_size + tc.vocab_size, tc.hidden_size] {
            return Err(format!(
                "token_embd.weight is {:?}, where the configuration has {} text and {} codec \
                 rows of {}",
                table.shape, tc.text_vocab_size, tc.vocab_size, tc.hidden_size
            ));
        }
        Ok(source)
    }

    /// The bytes of the files, which a load's progress counts up to.
    pub fn bytes(files: &[PathBuf]) -> std::io::Result<u64> {
        files
            .iter()
            .try_fold(0, |sum, f| std::fs::metadata(f).map(|m| sum + m.len()))
    }

    /// The first failure to read, if there was one.
    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|e| e.clone())
    }

    fn fail(&self, error: String) {
        if let Ok(mut first) = self.error.lock() {
            first.get_or_insert(error);
        }
    }

    fn info(&self, entry: &Entry) -> &TensorInfo {
        self.gguf.tensor(&entry.gguf).expect("checked at open")
    }

    /// The values of `entry`, in `E`, with the checkpoint's shape.
    fn values<E: Dense>(&self, entry: &Entry) -> std::io::Result<(Vec<usize>, Vec<E>)> {
        let info = self.info(entry);
        let shape = entry.part.shape(&info.shape);
        let values = match entry.part {
            Part::Whole | Part::Unsqueeze => {
                self.gguf.dense::<E>(&entry.gguf, RowOrder::AsStored)?.1
            }
            Part::Slice(index) => {
                let (_, bytes) = self.gguf.row_bytes(&entry.gguf, index..index + 1)?;
                let mut out = vec![E::default(); shape.iter().product()];
                dequantize(info.ggml_type, &bytes, &mut out);
                out
            }
            Part::Log | Part::LogInverse => {
                let (_, values) = self.gguf.dense::<f32>(&entry.gguf, RowOrder::AsStored)?;
                values
                    .into_iter()
                    .map(|v| {
                        E::from_f32(if entry.part == Part::Log {
                            v.ln()
                        } else {
                            (1.0 / v - 1e-9).ln()
                        })
                    })
                    .collect()
            }
            Part::Counts(_) => {
                return Ok((
                    shape.clone(),
                    vec![E::from_f32(1.0); shape.iter().product()],
                ));
            }
        };
        let bytes = match entry.part {
            Part::Slice(_) => info_len(info) / info.shape[0] as u64,
            _ => info_len(info),
        };
        self.read.fetch_add(bytes, Ordering::Relaxed);
        Ok((shape, values))
    }

    /// The talker's and the code predictor's tensors kept dense, under the checkpoint's names,
    /// dequantized into `dtype` as the store applies them: all but those in `taken`, which are
    /// blocks.
    pub fn talker_tensors(self: &Arc<Self>, taken: &[String], dtype: DType) -> Vec<StoreTensor> {
        self.tensors(&self.talker, taken, dtype)
    }

    /// The codec decoder's tensors, for a model on `device`. The decoder computes in f32, and
    /// that is what its vectors are given in; on a GPU its matrices and kernels are held in half
    /// precision and widened where they are used ([`super::kquant::widened`]). Those the files
    /// hold in it, all but the upsampling kernels, keep their values, but that a bf16 one goes
    /// into f16 on a device without bf16, where values under 1e-5 or so lose bits. The kernels
    /// are rounded from f32, 52 MiB less held: the audio is 68 to 73 dB from theirs, where
    /// holding the others in half precision, their values unchanged, leaves it at 73 to 77.
    pub fn decoder_tensors(self: &Arc<Self>, device: &Device) -> Vec<StoreTensor> {
        let gpu = burn_kquant::available(device);
        self.tensors_in(&self.decoder, &[], |entry, info| {
            let as_stored = matches!(entry.part, Part::Whole | Part::Slice(_) | Part::Unsqueeze);
            if !gpu || !as_stored || entry.part.shape(&info.shape).len() < 2 {
                return DType::F32;
            }
            match info.ggml_type {
                GgmlType::BF16 if device.supports_dtype(DType::BF16) => DType::BF16,
                _ if device.supports_dtype(DType::F16) => DType::F16,
                _ => DType::F32,
            }
        })
    }

    /// The codec encoder's tensors, in f32 too: none but a Base checkpoint's.
    pub fn encoder_tensors(self: &Arc<Self>) -> Vec<StoreTensor> {
        self.tensors(&self.encoder, &[], DType::F32)
    }

    fn tensors(
        self: &Arc<Self>,
        entries: &[Entry],
        taken: &[String],
        dtype: DType,
    ) -> Vec<StoreTensor> {
        let dtype = match dtype {
            DType::F16 | DType::BF16 => dtype,
            _ => DType::F32,
        };
        self.tensors_in(entries, taken, |_, _| dtype)
    }

    /// The tensors of `entries` but those in `taken`, each dequantized into the type `dtype`
    /// gives it.
    fn tensors_in(
        self: &Arc<Self>,
        entries: &[Entry],
        taken: &[String],
        dtype: impl Fn(&Entry, &TensorInfo) -> DType,
    ) -> Vec<StoreTensor> {
        entries
            .iter()
            .filter(|entry| !taken.contains(&entry.name))
            .map(|entry| {
                let info = self.info(entry);
                let dtype = dtype(entry, info);
                let shape = entry.part.shape(&info.shape);
                let source = Arc::clone(self);
                let entry = entry.clone();
                StoreTensor::from(bridge::deferred(
                    entry.name.clone(),
                    dtype,
                    Shape::from(shape),
                    None,
                    move || {
                        let fail = |e: std::io::Error| {
                            PackError::IoError(format!("reading {}: {e}", entry.gguf))
                        };
                        Ok(match dtype {
                            DType::F16 => data::<f16>(&source, &entry).map_err(fail)?,
                            DType::BF16 => data::<bf16>(&source, &entry).map_err(fail)?,
                            _ => data::<f32>(&source, &entry).map_err(fail)?,
                        })
                    },
                ))
            })
            .collect()
    }

    /// A source of the talker's and the code predictor's blocks: the talker file's, as it
    /// places them, and the code predictor's quantized as `precision` says.
    pub fn blocks(
        &self,
        precision: Precision,
        talker_layers: usize,
        code_predictor_layers: usize,
    ) -> GgufBlocks<'_> {
        GgufBlocks {
            source: self,
            precision,
            talker_layers,
            code_predictor_layers,
            taken: Mutex::new(Vec::new()),
        }
    }

    /// The talker's text table: the projected rows of the text tokens.
    pub fn text_rows(self: &Arc<Self>, rows: usize, width: usize) -> TextRows {
        TextRows {
            source: Arc::clone(self),
            rows,
            width,
        }
    }
}

/// The bytes `info` takes in its file.
fn info_len(info: &TensorInfo) -> u64 {
    let elements = info.elements() as u64;
    match info.ggml_type.block() {
        Some((values, bytes)) => elements / values as u64 * bytes as u64,
        None => 0,
    }
}

fn data<E: Dense + burn::tensor::Element>(
    source: &GgufCheckpoint,
    entry: &Entry,
) -> std::io::Result<TensorData> {
    let (shape, values) = source.values::<E>(entry)?;
    Ok(TensorData::new(values, shape))
}

/// The blocks of a [`GgufCheckpoint`], as the model asks for them by the checkpoint's names.
pub struct GgufBlocks<'a> {
    source: &'a GgufCheckpoint,
    precision: Precision,
    talker_layers: usize,
    code_predictor_layers: usize,
    taken: Mutex<Vec<String>>,
}

impl GgufBlocks<'_> {
    /// The names given as blocks, which the store then leaves alone.
    pub fn taken(&self) -> Vec<String> {
        self.taken.lock().map(|t| t.clone()).unwrap_or_default()
    }
}

impl BlockSource for GgufBlocks<'_> {
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<TensorData> {
        // Blocks wherever the safetensors path would make them, so that `QWEN_TTS_WEIGHTS`
        // and a CPU (every weight dense) mean the same; of the kind the file has, where it has
        // blocks.
        let kind = self
            .precision
            .kind(name, self.talker_layers, self.code_predictor_layers)?;
        let source = self.source;
        let entry = source.talker.iter().find(|e| e.name == name)?;
        let info = source.info(entry);
        if entry.part.shape(&info.shape) != [rows, cols] {
            source.fail(format!(
                "{} is {:?}, where the model's {name} is [{rows}, {cols}]",
                entry.gguf, info.shape
            ));
            return None;
        }
        let words = if info.block_kind().is_some() && entry.part == Part::Whole {
            match source.gguf.blocks(&entry.gguf, RowOrder::AsStored) {
                Ok(Some((_, words))) => {
                    source.read.fetch_add(info_len(info), Ordering::Relaxed);
                    words
                }
                Ok(None) => return None,
                Err(e) => {
                    source.fail(format!("reading {}: {e}", entry.gguf));
                    return None;
                }
            }
        } else {
            if !cols.is_multiple_of(burn_kquant::QK_K) || !info.ggml_type.is_readable() {
                return None;
            }
            match source.values::<f32>(entry) {
                Ok((_, values)) => quantize(kind, &values),
                Err(e) => {
                    source.fail(format!("reading {}: {e}", entry.gguf));
                    return None;
                }
            }
        };
        if let Ok(mut taken) = self.taken.lock() {
            taken.push(name.to_string());
        }
        let len = words.len();
        Some(TensorData::new(words, [len]))
    }
}

/// The talker's text table in a GGUF: the rows of `token_embd` before the codec's, the text
/// embedding with the text projection already applied, read a row at a time as a prompt needs
/// them.
pub struct TextRows {
    source: Arc<GgufCheckpoint>,
    rows: usize,
    width: usize,
}

impl TextRows {
    /// The number of text rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The width of a row, the talker's hidden size.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The table's bytes in the file, codec rows included: a load counts them as read.
    pub fn bytes(&self) -> u64 {
        self.source.gguf.tensor(TOKEN_EMBD).map_or(0, info_len)
    }

    /// The rows of `ids`, (1, len, width), in f32.
    pub fn read(&self, ids: &[u32]) -> Result<TensorData, String> {
        let ty = self
            .source
            .gguf
            .tensor(TOKEN_EMBD)
            .map_or(GgmlType::F32, |t| t.ggml_type);
        let mut out = vec![0f32; ids.len() * self.width];
        for (&id, row) in ids.iter().zip(out.chunks_exact_mut(self.width)) {
            let id = id as usize;
            if id >= self.rows {
                return Err(format!(
                    "token {id} is past the {} rows of the text embedding",
                    self.rows
                ));
            }
            let (_, bytes) = self
                .source
                .gguf
                .row_bytes(TOKEN_EMBD, id..id + 1)
                .map_err(|e| format!("reading the text embedding of token {id}: {e}"))?;
            dequantize(ty, &bytes, row);
        }
        Ok(TensorData::new(out, [1, ids.len(), self.width]))
    }
}

/// The GGUF files in `dir`: the talker and its `mmproj`, or nothing if there are none.
pub fn files_in(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_give_the_checkpoints_shapes() {
        assert_eq!(Part::Whole.shape(&[3, 4]), [3, 4]);
        assert_eq!(Part::Slice(2).shape(&[15, 2048, 256]), [2048, 256]);
        assert_eq!(Part::Unsqueeze.shape(&[256, 512]), [256, 512, 1]);
        assert_eq!(Part::Counts(None).shape(&[2048, 256]), [2048]);
        assert_eq!(Part::Counts(Some(3)).shape(&[15, 2048, 256]), [2048]);
    }

    #[test]
    fn the_codec_decoders_names_are_the_checkpoints() {
        let cfg: DecoderConfig = serde_json::from_value(serde_json::json!({
            "codebook_size": 2048, "codebook_dim": 512, "latent_dim": 1024, "decoder_dim": 1536,
            "hidden_size": 512, "intermediate_size": 1024, "num_attention_heads": 16,
            "num_key_value_heads": 16, "head_dim": 64, "num_hidden_layers": 8,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 8000,
            "sliding_window": 72, "num_quantizers": 16, "num_semantic_quantizers": 1,
            "upsample_rates": [8, 5, 4, 3], "upsampling_ratios": [2, 2], "hidden_act": "silu",
        }))
        .unwrap();
        let entries = decoder_entries(&cfg, 15);
        let find = |name: &str| {
            entries
                .iter()
                .find(|e| e.name == name)
                .unwrap_or_else(|| panic!("{name}"))
                .clone()
        };
        assert_eq!(
            find("decoder.decoder.2.block.4.act2.beta"),
            Entry::new(
                "decoder.decoder.2.block.4.act2.beta",
                "a.gen.wav.dac.blk.1.res.2.act2.beta",
                Part::LogInverse
            )
        );
        assert_eq!(
            find("decoder.decoder.5.alpha").gguf,
            "a.gen.wav.dac.post_snake.alpha"
        );
        assert_eq!(
            find("decoder.decoder.6.conv.bias").gguf,
            "a.gen.wav.dac.post_conv.bias"
        );
        assert_eq!(
            find("decoder.quantizer.rvq_rest.vq.layers.14._codebook.cluster_usage").part,
            Part::Counts(Some(14))
        );
        assert_eq!(
            find("decoder.upsample.1.1.dwconv.conv.weight").gguf,
            "a.gen.wav.up.blk.1.dwconv.weight"
        );
        assert_eq!(
            find("decoder.pre_transformer.layers.7.mlp_layer_scale.scale").gguf,
            "a.gen.wav.tfm.blk.7.ls2.weight"
        );
        // No name twice.
        let mut names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        names.sort_unstable();
        let len = names.len();
        names.dedup();
        assert_eq!(names.len(), len);
    }

    #[test]
    fn a_snakes_parameters_come_back_from_what_the_converter_wrote() {
        for (alpha, beta) in [(0.3f32, -1.2f32), (-2.0, 0.7), (0.0, 0.0)] {
            let written = (alpha.exp(), 1.0 / (beta.exp() + 1e-9));
            assert!((written.0.ln() - alpha).abs() < 1e-6);
            assert!(((1.0 / written.1 - 1e-9).ln() - beta).abs() < 1e-5);
        }
    }

    fn base_configs() -> (SpeakerEncoderConfig, EncoderConfig) {
        let codec: SpeechTokenizerConfig = serde_json::from_value(serde_json::json!({
            "decoder_config": {
                "codebook_size": 2048, "codebook_dim": 512, "latent_dim": 1024,
                "decoder_dim": 1536, "hidden_size": 512, "intermediate_size": 1024,
                "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 64,
                "num_hidden_layers": 8, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
                "max_position_embeddings": 8000, "sliding_window": 72, "num_quantizers": 16,
                "num_semantic_quantizers": 1, "upsample_rates": [8, 5, 4, 3],
                "upsampling_ratios": [2, 2], "hidden_act": "silu",
            },
            "encoder_config": {
                "audio_channels": 1, "num_filters": 64, "upsampling_ratios": [8, 6, 5, 4],
                "kernel_size": 7, "residual_kernel_size": 3, "last_kernel_size": 3,
                "dilation_growth_rate": 2, "compress": 2, "num_residual_layers": 1,
                "hidden_size": 512, "num_hidden_layers": 8, "num_attention_heads": 8,
                "num_key_value_heads": 8, "head_dim": 64, "intermediate_size": 2048,
                "hidden_act": "gelu", "norm_eps": 1e-5, "rope_theta": 10000.0,
                "max_position_embeddings": 8000, "sliding_window": 250, "num_quantizers": 32,
                "num_semantic_quantizers": 1, "codebook_size": 2048, "codebook_dim": 256,
                "vector_quantization_hidden_dimension": 256, "sampling_rate": 24000,
                "_frame_rate": 12.5, "attention_bias": false, "use_causal_conv": true,
                "use_conv_shortcut": false, "pad_mode": "constant",
            },
            "input_sample_rate": 24000, "output_sample_rate": 24000,
            "decode_upsample_rate": 1920, "encode_downsample_rate": 1920,
            "encoder_valid_num_quantizers": 16,
        }))
        .unwrap();
        let speaker: SpeakerEncoderConfig =
            serde_json::from_value(serde_json::json!({"enc_dim": 1024, "sample_rate": 24000}))
                .unwrap();
        (speaker, codec.encoder_config)
    }

    fn unique(entries: &[Entry]) -> bool {
        let mut names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        names.sort_unstable();
        let len = names.len();
        names.dedup();
        names.len() == len
    }

    #[test]
    fn the_speaker_encoders_names_are_the_checkpoints() {
        let (speaker, _) = base_configs();
        let entries = speaker_encoder_entries(&speaker);
        let gguf = |name: &str| {
            entries
                .iter()
                .find(|e| e.name == name)
                .unwrap_or_else(|| panic!("{name}"))
                .gguf
                .clone()
        };
        // The 76 tensors of the 0.6B and 1.7B Base checkpoints' speaker encoders.
        assert_eq!(entries.len(), 76);
        assert!(unique(&entries));
        assert_eq!(
            gguf("speaker_encoder.blocks.0.conv.weight"),
            "a.conv1d.0.weight"
        );
        assert_eq!(
            gguf("speaker_encoder.blocks.3.res2net_block.blocks.6.conv.bias"),
            "a.blk.3.res2.6.bias"
        );
        assert_eq!(
            gguf("speaker_encoder.blocks.2.tdnn1.conv.weight"),
            "a.blk.2.conv_pw1.weight"
        );
        assert_eq!(
            gguf("speaker_encoder.blocks.1.se_block.conv2.bias"),
            "a.blk.1.se_conv2.bias"
        );
        assert_eq!(gguf("speaker_encoder.mfa.conv.weight"), "a.conv_out.weight");
        assert_eq!(
            gguf("speaker_encoder.asp.tdnn.conv.bias"),
            "a.asp_tdnn.bias"
        );
        assert_eq!(gguf("speaker_encoder.asp.conv.weight"), "a.asp_attn.weight");
        assert_eq!(gguf("speaker_encoder.fc.weight"), "mm.a.fc.weight");
    }

    #[test]
    fn the_codec_encoders_names_are_the_checkpoints() {
        let (_, cfg) = base_configs();
        let entries = encoder_entries(&cfg, 15);
        let find = |name: &str| {
            entries
                .iter()
                .find(|e| e.name == name)
                .unwrap_or_else(|| panic!("{name}"))
                .clone()
        };
        assert!(unique(&entries));
        assert_eq!(
            find("encoder.encoder.layers.0.conv.bias").gguf,
            "a.seanet.conv_in.bias"
        );
        assert_eq!(
            find("encoder.encoder.layers.10.block.3.conv.weight").gguf,
            "a.seanet.blk.3.res_conv2.weight"
        );
        assert_eq!(
            find("encoder.encoder.layers.6.conv.weight").gguf,
            "a.seanet.blk.1.scale_conv.weight"
        );
        assert_eq!(
            find("encoder.encoder.layers.14.conv.weight").gguf,
            "a.seanet.conv_out.weight"
        );
        assert_eq!(
            find("encoder.encoder_transformer.layers.7.mlp.fc2.weight").gguf,
            "a.gen.enc.tfm.blk.7.ffn_down.weight"
        );
        assert_eq!(
            find("encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight"),
            Entry::new(
                "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight",
                "a.gen.enc.quant.rest.in_proj.weight",
                Part::Unsqueeze
            )
        );
        assert_eq!(
            find(
                "encoder.quantizer.acoustic_residual_vector_quantizer.layers.14.codebook.embed_sum"
            )
            .part,
            Part::Slice(14)
        );
        assert_eq!(
            find("encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.cluster_usage")
                .part,
            Part::Counts(None)
        );
    }

    #[test]
    fn a_base_mmproj_without_the_encoders_is_refused() {
        let (_, cfg) = base_configs();
        let all = |_: &str| true;
        assert_eq!(missing_for_cloning(&cfg, all), None);
        // ggml-org's Base mmproj: the speaker encoder, no codec encoder.
        let ggml_org =
            |name: &str| !name.starts_with("a.seanet.") && !name.starts_with("a.gen.enc.");
        let why = missing_for_cloning(&cfg, ggml_org).unwrap();
        assert!(why.contains("the codec's encoder"), "{why}");
        assert!(!why.contains("the speaker encoder"), "{why}");
        // A CustomVoice mmproj: neither.
        let why = missing_for_cloning(&cfg, |name| !name.starts_with("a.")).unwrap();
        assert!(
            why.contains("the speaker encoder") && why.contains("and the codec's encoder"),
            "{why}"
        );
    }

    /// The codec decoder of a GGUF checkpoint's `mmproj` (`QWEN_TTS_TEST_GGUF_DIR`) decodes as
    /// the one of its `speech_tokenizer/model.safetensors` (`QWEN_TTS_TEST_SAFETENSORS_DIR`),
    /// within what the bf16 copies of its f32 matrices and codebooks cost.
    #[test]
    #[ignore = "needs a checkpoint as safetensors and as GGUF"]
    fn the_codec_of_a_gguf_decodes_as_its_safetensors() {
        use crate::qwen3::config::SpeechTokenizerConfig;
        use crate::qwen3::speech_tokenizer::SpeechTokenizer;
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
        let codec: SpeechTokenizerConfig = serde_json::from_slice(
            &std::fs::read(st.join("speech_tokenizer/config.json")).unwrap(),
        )
        .unwrap();
        let read = Arc::new(AtomicU64::new(0));
        let mut from_st = SpeechTokenizer::load(
            &codec,
            &st.join("speech_tokenizer/model.safetensors"),
            &device,
            &read,
        )
        .unwrap();
        let files = files_in(&gg).unwrap();
        let source = Arc::new(GgufCheckpoint::open(&files, &config, &codec, &read).unwrap());
        let mut from_gguf = SpeechTokenizer::load_gguf(&codec, &source, &device, false).unwrap();

        let groups = config.talker_config.num_code_groups as u32;
        let codes: Vec<u32> = (0..40 * groups)
            .map(|i| (i * 2_654_435_761) % 2048)
            .collect();
        let a = from_st.decode(&codes, 40, 0);
        let b = from_gguf.decode(&codes, 40, 0);
        assert_eq!(a.len(), b.len());
        let power = |v: &mut dyn Iterator<Item = f32>| v.map(|x| f64::from(x * x)).sum::<f64>();
        let signal = power(&mut a.iter().copied());
        let snr = |b: &[f32]| {
            let noise = power(&mut a.iter().zip(b).map(|(x, y)| x - y));
            10.0 * (signal / noise).log10()
        };
        let gguf = snr(&b);
        // The floor: the safetensors' codec with every weight rounded to bf16, which is more
        // than the GGUF rounds (it keeps the convolutions in f16 or f32, the norms in f32).
        from_st.round_weights_to_bf16();
        let rounded = snr(&from_st.decode(&codes, 40, 0));
        eprintln!(
            "the codec from the GGUF: {gguf:.1} dB from the safetensors one; rounded to bf16, \
             {rounded:.1} dB"
        );
        assert!(
            gguf > rounded - 3.0,
            "{gguf} dB, against {rounded} dB rounded"
        );
    }

    /// The codec's encoder of a Base checkpoint's `mmproj` (`QWEN_TTS_TEST_GGUF_DIR`) gives the
    /// codes of a reference recording (`QWEN_TTS_TEST_REFERENCE`) that the one of its
    /// `speech_tokenizer/model.safetensors` (`QWEN_TTS_TEST_SAFETENSORS_DIR`) gives, all but a
    /// few: the GGUF keeps its transformer's matrices in f16.
    #[test]
    #[ignore = "needs a Base checkpoint as safetensors and as GGUF"]
    fn the_codec_encoder_of_a_gguf_encodes_as_its_safetensors() {
        use crate::qwen3::config::SpeechTokenizerConfig;
        use crate::qwen3::speech_tokenizer::SpeechTokenizer;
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
        let codec: SpeechTokenizerConfig = serde_json::from_slice(
            &std::fs::read(st.join("speech_tokenizer/config.json")).unwrap(),
        )
        .unwrap();
        let read = Arc::new(AtomicU64::new(0));
        let mut from_st = SpeechTokenizer::load_with_encoder(
            &codec,
            &st.join("speech_tokenizer/model.safetensors"),
            &device,
            &read,
        )
        .unwrap();
        let files = files_in(&gg).unwrap();
        let source = Arc::new(GgufCheckpoint::open(&files, &config, &codec, &read).unwrap());
        let mut from_gguf = SpeechTokenizer::load_gguf(&codec, &source, &device, true).unwrap();

        let pcm = crate::qwen3::test_reference();
        let a = from_st.encode(&pcm).unwrap();
        let b = from_gguf.encode(&pcm).unwrap();
        assert_eq!(a.len(), b.len());
        let groups = codec.encoder_valid_num_quantizers;
        let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
        let first = a
            .iter()
            .zip(&b)
            .step_by(groups)
            .filter(|(x, y)| x == y)
            .count();
        let frames = a.len() / groups;
        eprintln!(
            "the codec's encoder from the GGUF: {same} of {} codes as from the safetensors, \
             {first} of {frames} first codes",
            a.len()
        );
        // A code differs where a residual sits about as near two codebook entries; one
        // that differs changes what the codebooks after it are given.
        assert!(
            same * 100 >= a.len() * 95,
            "{same} of {} codes are the same",
            a.len()
        );
    }
}
