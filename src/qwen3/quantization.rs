//! Which of a checkpoint's projections become blocks, and the blocks themselves, made from its
//! bf16 weights as they are read.
//!
//! Quantizing takes most of a load: about 60 ns a value on one core, so 15 to 20 seconds for the
//! 1.7B talker on a six-core CPU. A [`BlockCache`] keeps the blocks of a load next to the
//! compiled kernels, so only the first load of a checkpoint pays.
//!
//! The mix follows llama.cpp's Q4_K_M, the default of its quantizer: Q4_K for most matrices,
//! Q6_K for the value and down projections of the first and last eighth of a stack's layers
//! and of every third layer between, and Q6_K for the output heads. The embeddings, the text
//! projection, the speaker encoder and the codec stay dense: they are read once a prompt, not
//! once a frame, or are small, or are where audible artefacts would show.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::tensor::{TensorData, bf16, f16};
pub use burn_kquant::BlockKind;

use crate::qwen3::kquant::BlockSource;

/// How one part of the model keeps its matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mix {
    /// Dense, in the compute type.
    Dense,
    /// llama.cpp's Q4_K_M: Q4_K, with Q6_K for some value and down projections.
    Q4KM,
    /// Q4_K for every matrix.
    Q4K,
    /// Q6_K for every matrix.
    Q6K,
}

impl Mix {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "dense" => Self::Dense,
            "q4km" => Self::Q4KM,
            "q4k" => Self::Q4K,
            "q6k" => Self::Q6K,
            _ => return None,
        })
    }

    /// The kind of layer `layer`'s matrix `tensor` of a stack of `layers`.
    fn kind(self, tensor: &str, layer: usize, layers: usize) -> Option<BlockKind> {
        match self {
            Self::Dense => None,
            Self::Q4K => Some(BlockKind::Q4K),
            Self::Q6K => Some(BlockKind::Q6K),
            Self::Q4KM => {
                let more = matches!(tensor, "self_attn.v_proj" | "mlp.down_proj")
                    && use_more_bits(layer, layers);
                Some(if more { BlockKind::Q6K } else { BlockKind::Q4K })
            }
        }
    }
}

/// llama.cpp's `use_more_bits`: the first and last eighth of the layers, and every third one
/// between.
fn use_more_bits(layer: usize, layers: usize) -> bool {
    layer < layers / 8 || layer >= 7 * layers / 8 || (layer - layers / 8) % 3 == 2
}

/// Which projections a load keeps as blocks: the talker's stack, the code predictor's, and the
/// output heads of both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Precision {
    pub talker: Mix,
    pub code_predictor: Mix,
    pub heads: Mix,
}

impl Precision {
    /// Every weight dense.
    pub const DENSE: Self = Self {
        talker: Mix::Dense,
        code_predictor: Mix::Dense,
        heads: Mix::Dense,
    };

    /// Q4_K_M for both stacks, Q6_K for the heads.
    pub const DEFAULT: Self = Self {
        talker: Mix::Q4KM,
        code_predictor: Mix::Q4KM,
        heads: Mix::Q6K,
    };

    /// What `QWEN_TTS_WEIGHTS` says: `dense`, `blocks` (the default), or parts named
    /// `talker=…,cp=…,heads=…`, each `dense`, `q4km`, `q4k` or `q6k`, the parts left out
    /// keeping the default's.
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim() {
            "" | "blocks" | "default" => return Ok(Self::DEFAULT),
            "dense" => return Ok(Self::DENSE),
            _ => {}
        }
        let mut precision = Self::DEFAULT;
        for part in spec.split(',') {
            let (name, mix) = part
                .split_once('=')
                .ok_or_else(|| format!("{part:?} is not part=mix"))?;
            let mix = Mix::parse(mix.trim()).ok_or_else(|| format!("unknown mix {mix:?}"))?;
            match name.trim() {
                "talker" => precision.talker = mix,
                "cp" | "code_predictor" => precision.code_predictor = mix,
                "heads" => precision.heads = mix,
                other => return Err(format!("unknown part {other:?}")),
            }
        }
        Ok(precision)
    }

    /// Whether any matrix is blocks.
    pub fn any_blocks(self) -> bool {
        self != Self::DENSE
    }

    /// The kind the checkpoint's tensor `name` is kept as, `None` for dense.
    pub fn kind(
        self,
        name: &str,
        talker_layers: usize,
        code_predictor_layers: usize,
    ) -> Option<BlockKind> {
        let name = name.strip_suffix(".weight")?;
        if name == "talker.codec_head" || name.starts_with("talker.code_predictor.lm_head.") {
            return self.heads.kind("head", 0, 1);
        }
        let (mix, rest, layers) = if let Some(rest) = name.strip_prefix("talker.model.layers.") {
            (self.talker, rest, talker_layers)
        } else {
            let rest = name.strip_prefix("talker.code_predictor.model.layers.")?;
            (self.code_predictor, rest, code_predictor_layers)
        };
        let (layer, tensor) = rest.split_once('.')?;
        let layer = layer.parse().ok()?;
        let projection = matches!(
            tensor,
            "self_attn.q_proj"
                | "self_attn.k_proj"
                | "self_attn.v_proj"
                | "self_attn.o_proj"
                | "mlp.gate_proj"
                | "mlp.up_proj"
                | "mlp.down_proj"
        );
        if !projection {
            return None;
        }
        mix.kind(tensor, layer, layers)
    }
}

/// One tensor's entry in a safetensors header.
#[derive(Debug, Clone, serde::Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// A safetensors file's tensors, read one at a time by name.
pub struct Safetensors {
    file: File,
    /// Where the data starts: the header's length and the header.
    start: u64,
    entries: HashMap<String, Entry>,
}

impl Safetensors {
    pub fn open(path: &Path) -> Result<Self, String> {
        let fail = |err: &dyn std::fmt::Display| format!("reading {}: {err}", path.display());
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
        header.remove("__metadata__");
        let entries = header
            .into_iter()
            .map(|(name, value)| Ok((name, serde_json::from_value(value).map_err(|e| fail(&e))?)))
            .collect::<Result<_, String>>()?;
        Ok(Self {
            file,
            start: 8 + len,
            entries,
        })
    }

    /// The bytes the tensor `name` takes in the file, 0 for one it does not hold.
    fn bytes(&self, name: &str) -> u64 {
        self.entries
            .get(name)
            .map_or(0, |entry| entry.data_offsets[1] - entry.data_offsets[0])
    }

    /// The tensor `name`, which must be a `rows × cols` matrix, as f32 values, and the bytes it
    /// took in the file.
    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<(Vec<f32>, u64), String> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| format!("the checkpoint has no {name}"))?;
        if entry.shape != [rows, cols] {
            return Err(format!(
                "{name} is {:?}, the configuration says [{rows}, {cols}]",
                entry.shape
            ));
        }
        let size = match entry.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            other => return Err(format!("{name} is stored as {other}")),
        };
        let [begin, end] = entry.data_offsets;
        if end.checked_sub(begin) != Some((rows * cols * size) as u64) {
            return Err(format!("{name} takes bytes {begin}..{end}"));
        }
        let mut bytes = vec![0u8; rows * cols * size];
        let mut file = &self.file;
        file.seek(SeekFrom::Start(self.start + begin))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| format!("reading {name}: {e}"))?;
        let values = match entry.dtype.as_str() {
            "BF16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b).to_f32())
                .collect(),
            "F16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b).to_f32())
                .collect(),
            _ => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        };
        Ok((values, end - begin))
    }
}

/// `values`, rows of whole blocks, quantized to `kind` and repacked, on every core.
pub fn quantize(kind: BlockKind, values: &[f32]) -> Vec<u32> {
    const BLOCK: usize = burn_kquant::QK_K;
    let blocks = values.len() / BLOCK;
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(blocks.div_ceil(64))
        .max(1);
    let per_thread = blocks.div_ceil(threads) * BLOCK;
    let parts: Vec<Vec<u32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = values
            .chunks(per_thread)
            .map(|chunk| {
                scope.spawn(move || burn_kquant::repack(kind, &burn_kquant::quantize(kind, chunk)))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a quantizing thread panicked"))
            .collect()
    });
    parts.concat()
}

/// Blocks made from a checkpoint's weights as the model asks for them, counting the bytes it
/// reads into `read`.
pub struct CheckpointBlocks {
    file: Safetensors,
    precision: Precision,
    talker_layers: usize,
    code_predictor_layers: usize,
    read: Arc<AtomicU64>,
    cache: Option<BlockCache>,
    /// The first failure, which the load reports once the model is built.
    error: std::sync::Mutex<Option<String>>,
}

impl CheckpointBlocks {
    pub fn new(
        file: Safetensors,
        precision: Precision,
        talker_layers: usize,
        code_predictor_layers: usize,
        read: Arc<AtomicU64>,
    ) -> Self {
        Self {
            file,
            precision,
            talker_layers,
            code_predictor_layers,
            read,
            cache: None,
            error: std::sync::Mutex::new(None),
        }
    }

    /// Takes the blocks from `cache` where it has them, and gives it the ones it has not.
    pub fn with_cache(mut self, cache: BlockCache) -> Self {
        self.cache = Some(cache);
        self
    }

    /// The first tensor that failed to read, if one did.
    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|e| e.clone())
    }

    /// Ends a load that succeeded: the cache keeps what it was given.
    pub fn finish(self) {
        if let Some(cache) = self.cache {
            cache.finish();
        }
    }

    fn fail(&self, error: String) {
        if let Ok(mut first) = self.error.lock() {
            first.get_or_insert(error);
        }
    }
}

impl BlockSource for CheckpointBlocks {
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<TensorData> {
        let kind = self
            .precision
            .kind(name, self.talker_layers, self.code_predictor_layers)?;
        if !cols.is_multiple_of(burn_kquant::QK_K) {
            return None;
        }
        let len = rows * cols / burn_kquant::QK_K * kind.words();
        if let Some(words) = self.cache.as_ref().and_then(|cache| cache.get(name, len)) {
            // Counted as read: the load's progress is the share of the files' bytes.
            self.read
                .fetch_add(self.file.bytes(name), Ordering::Relaxed);
            return Some(TensorData::new(words, [len]));
        }
        match self.file.matrix(name, rows, cols) {
            Ok((values, bytes)) => {
                self.read.fetch_add(bytes, Ordering::Relaxed);
                let words = quantize(kind, &values);
                if let Some(cache) = &self.cache {
                    cache.put(name, &words);
                }
                Some(TensorData::new(words, [len]))
            }
            Err(e) => {
                self.fail(e);
                None
            }
        }
    }
}

/// The blocks of one checkpoint at one [`Precision`], kept in a file so that only its first load
/// quantizes: the words of every matrix one after the other, then an index, its length and a
/// magic. A cache that is not whole (a load that failed or was killed) is no cache: it is
/// written under another name and renamed once the load succeeds.
///
/// Its name covers what its blocks depend on: the checkpoint file's size and modification time,
/// the precision and the format, see [`BlockCache::path`]. Any other cache of the same
/// checkpoint is removed when a new one is written, so a change of precision does not leave
/// the old blocks behind.
pub struct BlockCache {
    path: PathBuf,
    /// The words of the cached matrices, by name.
    index: Index,
    file: Option<File>,
    /// Where the matrices the cache did not have are written, when it is not whole.
    writer: std::sync::Mutex<Option<CacheWriter>>,
}

struct CacheWriter {
    out: BufWriter<File>,
    at: u64,
    index: Index,
}

/// Where each matrix's words are in a cache, by name: their offset in bytes and their count.
type Index = HashMap<String, (u64, usize)>;

const CACHE_MAGIC: &[u8; 8] = b"QTTSBLK1";

impl BlockCache {
    /// The cache of `checkpoint` at `precision` in the directory `dir`.
    pub fn path(dir: &Path, checkpoint: &Path, precision: Precision) -> Option<PathBuf> {
        let meta = std::fs::metadata(checkpoint).ok()?;
        let modified = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos();
        let key = format!(
            "{}|{}|{modified}|{precision:?}|{}",
            checkpoint.display(),
            meta.len(),
            String::from_utf8_lossy(CACHE_MAGIC)
        );
        let hash = key.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let stem = checkpoint.parent().and_then(Path::file_name).map_or_else(
            || "model".into(),
            |name| name.to_string_lossy().into_owned(),
        );
        Some(dir.join(format!("{stem}-{hash:016x}.blocks")))
    }

    /// The cache at `path`: what it holds if it is whole, and otherwise an empty one that
    /// writes what the load gives it.
    pub fn open(path: PathBuf) -> Self {
        let mut cache = Self {
            path,
            index: HashMap::new(),
            file: None,
            writer: std::sync::Mutex::new(None),
        };
        match Self::read_index(&cache.path) {
            Ok((file, index)) => {
                cache.file = Some(file);
                cache.index = index;
            }
            Err(err) => {
                if cache.path.exists() {
                    log::warn!("ignoring the block cache {}: {err}", cache.path.display());
                }
                cache.writer = std::sync::Mutex::new(cache.start_writing());
            }
        }
        cache
    }

    fn read_index(path: &Path) -> std::io::Result<(File, Index)> {
        let invalid = |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, what);
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        if len < 16 {
            return Err(invalid("too short"));
        }
        let mut trailer = [0u8; 16];
        file.seek(SeekFrom::Start(len - 16))?;
        file.read_exact(&mut trailer)?;
        if &trailer[8..] != CACHE_MAGIC {
            return Err(invalid("not a whole cache"));
        }
        let index_len = u64::from_le_bytes(trailer[..8].try_into().expect("eight bytes"));
        let start = (len - 16)
            .checked_sub(index_len)
            .ok_or_else(|| invalid("an index longer than the file"))?;
        let mut index = vec![0u8; usize::try_from(index_len).map_err(|_| invalid("index"))?];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut index)?;
        let index: Index =
            serde_json::from_slice(&index).map_err(|_| invalid("an unreadable index"))?;
        if index
            .values()
            .any(|&(offset, words)| offset + 4 * words as u64 > start)
        {
            return Err(invalid("an index past the blocks"));
        }
        Ok((file, index))
    }

    fn start_writing(&self) -> Option<CacheWriter> {
        let dir = self.path.parent()?;
        let created = std::fs::create_dir_all(dir)
            .and_then(|()| File::create(self.path.with_extension("partial")));
        match created {
            Ok(file) => Some(CacheWriter {
                out: BufWriter::with_capacity(1 << 20, file),
                at: 0,
                index: HashMap::new(),
            }),
            Err(err) => {
                log::warn!("not caching the blocks in {}: {err}", dir.display());
                None
            }
        }
    }

    /// The `len` words of `name`, if the cache holds them.
    fn get(&self, name: &str, len: usize) -> Option<Vec<u32>> {
        let &(offset, words) = self.index.get(name)?;
        if words != len {
            return None;
        }
        let mut bytes = vec![0u8; 4 * len];
        let mut file = self.file.as_ref()?;
        file.seek(SeekFrom::Start(offset))
            .and_then(|_| file.read_exact(&mut bytes))
            .ok()?;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect(),
        )
    }

    /// Writes the words of `name`, when the cache is being written.
    fn put(&self, name: &str, words: &[u32]) {
        let Ok(mut writer) = self.writer.lock() else {
            return;
        };
        let Some(w) = writer.as_mut() else {
            return;
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        if let Err(err) = w.out.write_all(&bytes) {
            log::warn!("not caching the blocks: {err}");
            *writer = None;
            return;
        }
        w.index.insert(name.to_string(), (w.at, words.len()));
        w.at += bytes.len() as u64;
    }

    /// Completes a cache being written: its index, then its name. Removes the other caches of
    /// the same checkpoint.
    fn finish(self) {
        let Some(mut w) = self.writer.into_inner().ok().flatten() else {
            return;
        };
        let partial = self.path.with_extension("partial");
        let done = (|| {
            let index = serde_json::to_vec(&w.index).map_err(std::io::Error::other)?;
            w.out.write_all(&index)?;
            w.out.write_all(&(index.len() as u64).to_le_bytes())?;
            w.out.write_all(CACHE_MAGIC)?;
            w.out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
            std::fs::rename(&partial, &self.path)
        })();
        if let Err(err) = done {
            log::warn!("not caching the blocks in {}: {err}", self.path.display());
            let _ = std::fs::remove_file(&partial);
            return;
        }
        // The other caches of this checkpoint: same name up to the hash.
        let (Some(dir), Some(name)) = (self.path.parent(), self.path.file_name()) else {
            return;
        };
        let name = name.to_string_lossy();
        let Some((stem, _)) = name.rsplit_once('-') else {
            return;
        };
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let other = entry.file_name().to_string_lossy().into_owned();
                if other != name
                    && other.rsplit_once('-').is_some_and(|(s, _)| s == stem)
                    && other.ends_with(".blocks")
                {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        log::info!("cached the blocks in {}", self.path.display());
    }
}

/// Zero blocks of the kinds a load would make, for a model that only compiles kernels.
pub struct ZeroBlocks {
    pub precision: Precision,
    pub talker_layers: usize,
    pub code_predictor_layers: usize,
}

impl BlockSource for ZeroBlocks {
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<TensorData> {
        let kind = self
            .precision
            .kind(name, self.talker_layers, self.code_predictor_layers)?;
        if !cols.is_multiple_of(burn_kquant::QK_K) {
            return None;
        }
        let len = rows * cols / burn_kquant::QK_K * kind.words();
        Some(TensorData::new(vec![0u32; len], [len]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mix_is_llama_cpps_q4_k_m() {
        let p = Precision::DEFAULT;
        let kind = |name: &str| p.kind(name, 28, 5);
        assert_eq!(kind("talker.codec_head.weight"), Some(BlockKind::Q6K));
        assert_eq!(
            kind("talker.code_predictor.lm_head.3.weight"),
            Some(BlockKind::Q6K)
        );
        assert_eq!(
            kind("talker.model.layers.0.self_attn.q_proj.weight"),
            Some(BlockKind::Q4K)
        );
        // 28 layers: the first 3, the last 4, and every third from 3 + 2.
        let v = |layer: usize| {
            kind(&format!(
                "talker.model.layers.{layer}.self_attn.v_proj.weight"
            ))
        };
        let more: Vec<usize> = (0..28).filter(|&l| v(l) == Some(BlockKind::Q6K)).collect();
        assert_eq!(more, [0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]);
        assert_eq!(
            kind("talker.code_predictor.model.layers.2.mlp.down_proj.weight"),
            Some(BlockKind::Q6K)
        );
        assert_eq!(
            kind("talker.code_predictor.model.layers.1.mlp.up_proj.weight"),
            Some(BlockKind::Q4K)
        );
        assert_eq!(kind("talker.model.codec_embedding.weight"), None);
        assert_eq!(kind("talker.text_projection.linear_fc1.weight"), None);
        assert_eq!(kind("talker.model.layers.0.input_layernorm.weight"), None);
    }

    #[test]
    fn a_precision_is_parsed_from_its_parts() {
        assert_eq!(Precision::parse("dense"), Ok(Precision::DENSE));
        assert_eq!(Precision::parse(""), Ok(Precision::DEFAULT));
        assert_eq!(
            Precision::parse("cp=q6k, heads=dense"),
            Ok(Precision {
                talker: Mix::Q4KM,
                code_predictor: Mix::Q6K,
                heads: Mix::Dense,
            })
        );
        assert!(Precision::parse("talker=q3k").is_err());
        assert!(Precision::parse("codec=q4k").is_err());
    }

    /// A cache gives back what a load put into it once the load finished, and nothing before;
    /// a cache cut short is ignored and rewritten; a new cache of a checkpoint removes its
    /// other ones.
    #[test]
    fn a_block_cache_gives_back_what_a_finished_load_put() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model-0000000000000001.blocks");
        let other = dir.path().join("model-0000000000000002.blocks");
        std::fs::write(&other, b"an old cache").unwrap();

        let cache = BlockCache::open(path.clone());
        assert_eq!(cache.get("a", 3), None);
        cache.put("a", &[1, 2, 3]);
        cache.put("b", &[u32::MAX]);
        drop(cache);
        // Not finished: no cache.
        assert!(!path.exists());

        let cache = BlockCache::open(path.clone());
        cache.put("a", &[1, 2, 3]);
        cache.put("b", &[u32::MAX]);
        cache.finish();
        assert!(path.exists());
        assert!(!other.exists());

        let cache = BlockCache::open(path.clone());
        assert_eq!(cache.get("a", 3), Some(vec![1, 2, 3]));
        assert_eq!(cache.get("b", 1), Some(vec![u32::MAX]));
        assert_eq!(cache.get("a", 4), None);
        assert_eq!(cache.get("c", 1), None);
        drop(cache);

        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        let cache = BlockCache::open(path.clone());
        assert_eq!(cache.get("a", 3), None);
    }
}
