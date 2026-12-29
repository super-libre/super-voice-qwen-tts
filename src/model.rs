// SPDX-License-Identifier: GPL-3.0-only
//! The Qwen TTS session: talker, code predictor, and the codec.
//!
//! Synthesis runs in two halves. The *talker* — a Qwen transformer — generates
//! frames of codec tokens, autoregressively, and the codec *decoder* turns
//! those tokens into audio. Because the frames arrive one at a time, audio can
//! be decoded and sent while the rest of the utterance is still being
//! generated, which is what keeps time-to-first-sound near a second instead of
//! near the length of the utterance.
//!
//! The model itself is Burn's, vendored in [`crate::qwen3`]. Everything here is
//! the part that faces the daemon: which device to run on, how a `/v1` request
//! becomes a prompt, and how generated frames become streamed samples.
//!
//! # Serving a later generation
//!
//! Nothing here names Qwen3, and the parts that vary between checkpoints are
//! read from the files rather than assumed: the frame rate and the sample rate
//! come from the codec config, the speakers and languages from the talker
//! config. Three things would still have to be checked before adding a new
//! generation to the manifest — [`crate::qwen3`] must implement it, [`Kind`]
//! must recognize its `tts_model_type`, and the chat template in
//! [`crate::prompt`] must be the one it was trained with.
//!
//! Everything here is synchronous and compute-bound, and the model wants `&mut`,
//! so the whole thing lives behind one lock and callers run it off the async
//! runtime.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use burn::prelude::{Device, Tensor};
use burn::tensor::DType;
use tokenizers::Tokenizer;

use crate::lang;
use crate::progress::{Finish, Measure, Phase, Report, Step, Tracker};
use crate::prompt;
use crate::qwen3::config::{Config, SpeechTokenizerConfig};
use crate::qwen3::model::{
    GenerationConfig, IclReference, Next, Prompt, Qwen3Tts as Talker, Voice,
};
use crate::qwen3::speech_tokenizer::SpeechTokenizer;
use crate::voices::{self, Requested};

/// Codec frames per second of the 12 Hz tokenizer the Qwen3 checkpoints use.
///
/// The frame caps below were sized against this rate, and the tests that check
/// them are all that read it. A loaded model computes its own rate from the
/// codec it actually mapped, so a generation whose tokenizer runs at a
/// different rate needs no edit here — only the caps would want revisiting.
#[cfg(test)]
const NOMINAL_FRAMES_PER_SECOND: f64 = 12.5;

/// Longest utterance the talker is allowed to generate, in codec frames.
///
/// About 164 seconds of speech. Far more than the `max_input_chars` of any
/// model here can produce — a 500-character chunk is well under a minute — so
/// it never truncates real speech, and it bounds a talker that fails to emit
/// its end-of-speech token before the daemon's 32 MiB per-response audio cap
/// aborts the stream with nothing useful said.
const MAX_NEW_TOKENS: usize = 2048;

/// The text the warm-up generates from, and then throws away.
///
/// Only its length is load-bearing; nothing listens to the words. Prefixes of
/// it are taken at [`WARM_UP_LENGTHS`], so it has to be at least as long as the
/// largest of them.
const WARM_UP_TEXT: &str = "\
    Speech starts before the utterance is finished, because the talker emits \
    codec frames and the decoder turns them into audio while the rest of the \
    sentence is still being generated. None of this text is ever heard by \
    anyone at all: it exists so that the kernels behind a request are compiled \
    and tuned while the model is still being loaded, rather than while somebody \
    is waiting to hear the first syllable of something they asked for. The \
    length of this passage is the only thing about it that matters at all.";

/// Prompt lengths, in characters, the warm-up generates at.
///
/// A ladder rather than one length, because `CubeCL` keys its autotune entries
/// on the shape of the problem and the prefix pass takes its shape from the
/// prompt. The entries are rounded, so one prompt covers a span of nearby
/// lengths, but only a span: a request outside every rung's span pays for its
/// own tuning on its first use, through the whole utterance.
///
/// These five span the `max_input_chars` every model in the manifest declares.
/// A request longer than the last of them pays its own tuning once, which only
/// raising that cap can reach.
const WARM_UP_LENGTHS: [usize; 5] = [60, 150, 260, 370, 480];

/// Frames the deep warm-up generates, when it runs at all.
///
/// The rungs above each stop after one chunk, which tunes the shapes that
/// depend on the *prompt*. It leaves one thing cold: the talker's key/value
/// cache starts a few hundred positions past the prompt and doubles when a
/// generation outgrows it, re-capturing the graph and tuning the wider shapes
/// as it goes. Twenty-five frames never reach that, so without this pass the
/// first long request pays for it, spread through its generation rather than
/// in front of it, where its time to first audio does not show it.
///
/// Thirty seconds of speech, which is past the first doubling for every prompt
/// length above.
const DEEP_WARM_UP_FRAMES: usize = 375;

/// Prompt lengths, in positions, the warm-up runs the talker's prefix pass at,
/// beyond the ones the ladder's prompts have.
///
/// A prompt is the text, and around it a description or instructions, a
/// cloned voice's reference, the chat template: a short sentence in a
/// speaker's voice is a dozen positions, or fifty behind [`DEFAULT_TONE`],
/// five hundred characters of English behind a description about a hundred
/// and sixty, and five hundred of Chinese, Japanese or Korean, which take
/// three or four tokens for every five characters, up to about four
/// hundred. The kernels are tuned per power of two of that length, so these
/// are the powers of two up to the longest a request within the manifest's
/// `max_input_chars` of 500 makes behind any of the designs. A prompt past
/// 512 positions, which only a description or instructions of hundreds of
/// tokens make, tunes its length on first use.
///
/// Every checkpoint warms all of them, 16 too where no prompt is that short:
/// tuning a row compiles every candidate at its length, and some of those
/// kernels are the ones a prompt in another row's span runs. Without 16, the
/// first prompt of about fifty positions behind a design compiled an
/// attention kernel after the load, three seconds of a short sentence's time
/// to first audio on CUDA. The ladder's prompts are in the spans of 64 and
/// 128, but a prompt of exactly that many positions runs a kernel of its own:
/// without them, the first sentence that made one took two or three seconds
/// longer.
const WARM_UP_PREFIX_ROWS: [usize; 6] = [16, 32, 64, 128, 256, 512];

/// Long texts the warm-up generates a chunk of on a first load, with the
/// language each is spoken in: plain English of about six hundred
/// characters, which is between 128 and 256 positions behind a design and in
/// a speaker's voice both, and Chinese that is between 256 and 512.
///
/// The prefix rows tune those lengths, but on zeros, at a power of two, and
/// through the talker alone. A real prompt in their span also runs the text
/// projection and the fusions around it at its own length, and on CUDA those
/// compiled half a dozen kernels, five or six seconds, inside the first long
/// English request and one more, a second and a half, inside the first long
/// Chinese one. A chunk of each compiles them here.
const WARM_UP_LONG_TEXTS: [(&str, &str); 2] = [
    (
        "en",
        "\
    We went to the market early on Saturday to buy bread, eggs and some fresh fruit for the \
    week. The man at the first stand told us that the apples came from a farm just up the \
    road, so we took a bag of them and a jar of honey too. On the way home it started to \
    rain, and we had to wait under the old bridge for a while until it stopped. By the time \
    we got back the kids were up and asking for pancakes, so we made a big stack and ate \
    them all with the honey. Then we all went back to bed. When we woke up again it was \
    almost noon, the rain was gone and the sun was out over the fields.",
    ),
    (
        "zh",
        "\
    星期六一大早，我们去市场买面包、鸡蛋和这个星期要吃的新鲜水果。第一个摊位的老板告\
    诉我们，这些苹果是从路那头的农场摘来的，所以我们买了一袋，又买了一罐蜂蜜。回家的\
    路上下起了雨，我们只好在老桥下面等了一会儿，直到雨停。等我们回到家，孩子们已经起\
    床了，吵着要吃煎饼，于是我们做了一大摞，配着蜂蜜全吃光了。下午天晴了，我们带着孩\
    子去河边散步，看见几个老人在钓鱼，还有一群鸭子在水里游来游去。孩子们把剩下的面包\
    撕成小块喂给鸭子，鸭子们抢得很热闹。傍晚的时候，邻居送来一篮自己种的西红柿和黄瓜\
    ，我们留她一起吃晚饭。大家聊起小时候的事情，一直聊到很晚才散。第二天早上，我们把\
    院子打扫干净，又给花浇了水，然后坐在门口喝茶，看太阳慢慢升起来。中午我们去镇上的\
    书店，孩子们各挑了一本画册，我买了一本讲种菜的书。回来的公交车上人不多，我们坐在\
    最后一排，看着窗外的田地和远处的山。到家以后，大家都有点累了，就早早地洗了澡，躺\
    在床上听着外面的虫叫声睡着了。这样的周末虽然简单，却让人觉得很踏实。",
    ),
];

/// Sizes of the talker's cache the warm-up decodes a few frames at.
///
/// The decode step attends over the whole cache, so its kernels are tuned per
/// size, and the cache is sized from the prompt and doubles as the generation
/// outgrows it: 512 positions holds the ladder's prompts, 1024 a long prompt
/// or a long utterance, 2048 both. Past that is two minutes of speech, which
/// one request's text does not reach.
const WARM_UP_CAPACITIES: [usize; 2] = [1024, 2048];

/// Frames the warm-up decodes at each of [`WARM_UP_CAPACITIES`]: enough for
/// the step to run, captured, more than once.
const CAPACITY_WARM_UP_FRAMES: usize = 3;

/// The cloned voices a checkpoint that clones warms up with as an in-context
/// example, as `(seconds of reference, characters of text)`.
///
/// A voice registered with its transcript is spoken by continuing its
/// recording: the prompt holds the reference's codec frames, and its
/// transcript is read before the text, so the prefix pass takes its length
/// from the recording and the text's projection from both texts. A recording
/// is up to `clone_ref_seconds`, thirty, and these span the powers of two
/// that makes of both, at the lengths of text the ladder runs. Their frames
/// are invented, as the warm-up's voice is, so the codec's encoder, which a
/// real recording's length keys, is still tuned when one is registered.
const ICL_WARM_UP: [(usize, usize); 5] = [(6, 60), (10, 480), (20, 480), (30, 60), (30, 480)];

/// Characters of transcript per second of a cloned voice's recording, for
/// the invented transcripts of [`ICL_WARM_UP`]: about what reading aloud
/// makes.
const ICL_WARM_UP_CHARS_PER_SECOND: usize = 15;

/// The id the warm-up registers its invented voice under.
///
/// Not a uuid, so it cannot collide with one the daemon sends: the daemon's
/// ids are `voice:<uuid>` and this one is never parsed from a request.
const WARM_UP_VOICE: &str = "warm-up";

/// Seconds of invented audio the warm-up clones from.
///
/// A real reference is whatever the user recorded, trimmed to the manifest's
/// `clone_ref_seconds`, so its exact length is not knowable here. What this
/// buys is the part that does not depend on it: a generation conditioned on an
/// embedding rather than on a speaker, which is every request such a checkpoint
/// will ever serve. The encoders are tuned when a real voice is registered.
const WARM_UP_REFERENCE_SECONDS: u32 = 5;

/// Audio for the warm-up to clone a voice from.
///
/// Two tones under a slow tremolo rather than silence or noise: silence gives
/// the mel filterbank a log of zero, and the point is only to put a signal with
/// energy across the band through the encoders, not to sound like anything.
#[allow(clippy::cast_precision_loss)]
fn warm_up_reference(sample_rate: u32, seconds: u32) -> Vec<f32> {
    let rate = sample_rate as f32;
    let samples = (sample_rate as usize) * (seconds as usize);
    (0..samples)
        .map(|i| {
            let t = i as f32 / rate;
            let tremolo = 0.5f32.mul_add((std::f32::consts::TAU * 3.0 * t).sin(), 0.5);
            0.25 * tremolo
                * ((std::f32::consts::TAU * 220.0 * t).sin()
                    + 0.5 * (std::f32::consts::TAU * 1310.0 * t).sin())
        })
        .collect()
}

/// How slow the ladder has to be before the deep warm-up is worth running.
///
/// The work the deep pass does is tuning, and tuning is kept on disk, so it is
/// paid once per host and build rather than once per process — which is why it
/// must not be paid on every load. The ladder itself is the probe: it is quick
/// against a warm cache and slow against a cold one, so a slow ladder means
/// this process is the one that would have handed the bill to the first
/// request.
const DEEP_WARM_UP_THRESHOLD: std::time::Duration = std::time::Duration::from_secs(10);

/// Frames decoded at a time while streaming: two seconds of audio.
///
/// This is the floor on how often audio can be sent, so it is also most of
/// time-to-first-sound. Smaller chunks send sooner but re-decode the context
/// below more often.
const STREAM_CHUNK_FRAMES: usize = 25;

/// Frames of already-decoded history each chunk is decoded behind, at most.
///
/// The decoder states how much history makes a chunk come out exactly as a
/// decode of the whole utterance would —
/// [`SpeechTokenizer::decode_context_frames`], 580 frames for the 12 Hz codec,
/// since its eight windowed attention layers compound — and carrying all of it
/// would decode 24 frames for every one heard. Most of it buys nothing
/// audible: behind 150 frames the seams already sit under the decoder's own
/// arithmetic noise, so every frame past it is paid for and not heard. The
/// measurement is in `docs/port-notes.md`.
const STREAM_CONTEXT_FRAMES: usize = 150;

/// How far ahead of the listener a stream sends, in seconds of speech.
///
/// A GPU makes speech several times faster than it is heard, and sound that has been sent cannot
/// be taken back. So what a listener is not about to need waits here as frames until its turn or
/// the end of the speech, whichever comes first: when a reading then goes wrong, what waits can
/// be drawn again, see [`Watch`]. The daemon plays from what it was sent, so this is also the
/// pause in generating that a listener would not notice.
const SEND_AHEAD_SECONDS: f64 = 5.0;

/// How undecided the talker may be over the first [`STREAM_CHUNK_FRAMES`] frames, on average and
/// in nats, before they are drawn again.
///
/// A reading that is nonsense from its first word on starts this way: the talker spreads its
/// bets where in a sound one it knows what comes. It has to be caught here, before any of it is
/// sent: drawn again from its start such a reading comes out sound, from two seconds in it stays
/// nonsense. A listener hears nothing of it but a later start, by the quarter of a second those
/// frames take. The counts behind this and the figures below are in `docs/port-notes.md`.
const UNSURE_START: f32 = 1.35;

/// How often an unsure start is drawn again. When none is sure, the surest of them is taken.
const OTHER_STARTS: usize = 3;

/// How undecided the talker is over [`LOST_FRAMES`] frames when it has lost its place in the
/// text, on average and in nats.
///
/// From there it goes on with sounds or laughter and seldom finds an end. It shows in nothing
/// else: the end-of-speech token stays as unlikely as in any other reading.
const LOST: f32 = 1.5;

/// The frames [`LOST`] is taken over, three seconds of speech.
const LOST_FRAMES: usize = 36;

/// How far before the frames that gave it away a lost reading is drawn again, the first time;
/// twice as far each time after.
///
/// The talker is off the text before it is undecided about it. Drawn again from within a second
/// or two of there it stays lost, and from much earlier a long text is spoken anew for nothing.
const BACK_FRAMES: usize = 100;

/// How often a reading that loses its place, or finds no end, is drawn again from what the
/// listener has not been sent yet. After that it goes on as it is, up to its limit.
const SECOND_TRIES: usize = 6;

/// The frames a reading may take before it counts as one that finds no end: these per token of
/// its text, and [`LIMIT_FRAMES`] on top.
///
/// What [`LOST`] misses is stopped here rather than at [`MAX_NEW_TOKENS`], after 164 seconds.
/// Speech takes about four frames a token: of 14,232 sound readings two took more than this,
/// and all 114 endless ones did.
const LIMIT_FRAMES_PER_TOKEN: usize = 8;

/// [`LIMIT_FRAMES_PER_TOKEN`] for a request that says how to speak, which may ask for slow
/// speech and long pauses.
const LIMIT_FRAMES_PER_TOKEN_DIRECTED: usize = 12;

/// The frames every text gets on top of [`LIMIT_FRAMES_PER_TOKEN`], for the pauses around and
/// inside a short one.
const LIMIT_FRAMES: usize = 40;

/// The frames a text of `tokens` tokens may take, see [`LIMIT_FRAMES_PER_TOKEN`].
fn frame_limit(tokens: usize, directed: bool) -> usize {
    let per_token = if directed {
        LIMIT_FRAMES_PER_TOKEN_DIRECTED
    } else {
        LIMIT_FRAMES_PER_TOKEN
    };
    LIMIT_FRAMES + per_token * tokens
}

/// How a speaker's voice speaks when a request says nothing about it, on a checkpoint that
/// follows instructions.
///
/// Without a word about the tone the talker picks one at the start of each request and keeps it:
/// one sentence comes out cheerful and the next one sad. English for a text of any language,
/// which the checkpoint follows as well as the text's own. A request's own instructions take its
/// place, or else the `speaking_style` option, whose default is this text.
const DEFAULT_TONE: &str = "Speak in a clear voice at a medium pace, friendly and even, like \
    telling a colleague something in passing. No strong emotion.";

/// How a request is spoken: as it asks, or else in [`DEFAULT_TONE`] where a checkpoint `follows`
/// instructions and nothing else sets the tone. A description says how its voice speaks, and a
/// clone speaks as its recording does.
fn tone(asked: Option<&str>, follows: bool) -> Option<&str> {
    asked.or(follows.then_some(DEFAULT_TONE))
}

/// What a request asks for: its own instructions, or else the `speaking_style` option, which only
/// a checkpoint that `follows` instructions reads.
///
/// The option at its default asks for nothing. The daemon sends that text while the user has set
/// nothing, and it must not count as a request to speak slowly, see [`frame_limit`].
fn asked<'a>(
    instructions: Option<&'a str>,
    style: Option<&'a str>,
    follows: bool,
) -> Option<&'a str> {
    instructions.or(style.filter(|s| follows && *s != DEFAULT_TONE))
}

/// Follows a reading and says when to draw it again: when its start is unsure, when the talker
/// has lost its place, and when it finds no end.
struct Watch {
    /// How undecided the talker was at each frame.
    undecided: Vec<f32>,
    /// The frames drawn again last start here.
    drawn_from: usize,
    /// See [`frame_limit`]; `None` for a warm-up, which nobody listens to.
    limit: Option<usize>,
    tries: usize,
    /// The frame from which on the talker is [`LOST`] in this draw, if it is.
    lost_from: Option<usize>,
    /// The most undecided [`LOST_FRAMES`] so far, for the log.
    most: f32,
    /// The unsure starts so far: how undecided at each frame, and the frames' codes.
    starts: Vec<(Vec<f32>, Vec<u32>)>,
}

/// What [`Watch`] makes of a reading so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Course {
    Fine,
    /// The talker doesn't know how to begin.
    Unsure,
    /// It has lost its place in the text.
    Lost,
    /// The reading reached its limit without an end.
    Endless,
}

/// What follows an unsure start, see [`Watch::other_start`].
#[derive(Debug, PartialEq, Eq)]
enum OtherStart {
    Draw,
    Keep,
    Take(Vec<u32>),
}

impl Watch {
    fn new(limit: Option<usize>) -> Self {
        Self {
            undecided: Vec::new(),
            drawn_from: 0,
            limit,
            tries: SECOND_TRIES,
            lost_from: None,
            most: 0.,
            starts: Vec::new(),
        }
    }

    /// Takes how undecided the talker was at the next frame.
    fn after_frame(&mut self, undecided: f32) -> Course {
        self.undecided.push(undecided);
        let frames = self.undecided.len();
        let Some(limit) = self.limit else {
            return Course::Fine;
        };
        if frames >= limit {
            return Course::Endless;
        }
        if frames == STREAM_CHUNK_FRAMES && self.start() > UNSURE_START {
            return Course::Unsure;
        }
        let new = &self.undecided[self.drawn_from..];
        // Only over frames of the same draw: what was undecided before is not taken back.
        let lost = new.len() >= LOST_FRAMES && {
            let last = mean(&new[new.len() - LOST_FRAMES..]);
            self.most = self.most.max(last);
            last > LOST
        };
        if lost {
            self.lost_from.get_or_insert(frames - LOST_FRAMES);
            Course::Lost
        } else {
            Course::Fine
        }
    }

    /// How undecided the talker was over the first frames.
    fn start(&self) -> f32 {
        mean(&self.undecided[..self.undecided.len().min(STREAM_CHUNK_FRAMES)])
    }

    /// What follows an unsure start, whose frames are `codes`: another one, or the surest there
    /// was, its codes returned unless they are the last ones.
    fn other_start(&mut self, codes: &[u32]) -> OtherStart {
        let start = (std::mem::take(&mut self.undecided), codes.to_vec());
        self.starts.push(start);
        if self.starts.len() <= OTHER_STARTS {
            // The first frame is the same in every reading, and nobody is undecided about it.
            self.undecided = self.starts[0].0[..1].to_vec();
            self.drawn_from = 1;
            return OtherStart::Draw;
        }
        let last = self.starts.len() - 1;
        let surest = (0..=last)
            .min_by(|&a, &b| mean(&self.starts[a].0).total_cmp(&mean(&self.starts[b].0)))
            .unwrap_or(last);
        self.undecided.clone_from(&self.starts[surest].0);
        self.drawn_from = self.undecided.len();
        if surest == last {
            OtherStart::Keep
        } else {
            OtherStart::Take(std::mem::take(&mut self.starts[surest].1))
        }
    }

    /// The frames to go back to, `sent` of them with the listener: `None` when no try is left, or
    /// when as much is out as the text takes, which leaves nothing to gain.
    fn go_back(&mut self, sent: usize) -> Option<usize> {
        // The first frame is the same in every reading.
        let sent = sent.max(1);
        if self.tries == 0 || self.limit.is_none_or(|limit| sent > limit / 2) {
            return None;
        }
        let back = BACK_FRAMES << (SECOND_TRIES - self.tries);
        let kept = self.lost_from.map_or(sent, |lost| {
            // Where it was lost is known, so what is sound before that is kept.
            lost.saturating_sub(back).max(sent)
        });
        self.tries -= 1;
        self.lost_from = None;
        self.undecided.truncate(kept);
        self.drawn_from = kept;
        Some(kept)
    }

    /// The frames worth hearing of a reading that found no end: those before the talker was
    /// lost, and of one past its limit no more than its text takes, about half of that.
    fn sound(&self) -> usize {
        let frames = self.undecided.len();
        let spoken = match self.limit {
            Some(limit) if frames >= limit => limit / 2,
            _ => frames,
        };
        self.lost_from.map_or(spoken, |lost| lost.min(spoken))
    }
}

/// The mean of `values`, zero for none.
#[allow(clippy::cast_precision_loss)]
fn mean(values: &[f32]) -> f32 {
    values.iter().sum::<f32>() / values.len().max(1) as f32
}

/// A seed for one request's sampling, drawn from the process's entropy.
///
/// The vendored [`GenerationConfig`] defaults to one fixed seed, which is what
/// a demo wants: the same text plays the same way twice. A service must not.
/// Sampling decides how an utterance comes out — a draw can fade, clip or
/// rush — and with one seed the same sentence gets the same draw every time it
/// is spoken, with no way out but changing the words; the reference
/// implementation draws fresh noise on every call. The seed goes in the log
/// with the utterance, so a draw worth studying can still be repeated.
fn fresh_seed() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(0u64)
}

/// The `[[options]]` entry a request's sampling temperature arrives under.
///
/// The name is half a contract: `server.rs` reads the header the daemon spells
/// it as, and the tests either side are what hold the two together.
pub const TEMPERATURE_OPTION: &str = "temperature";

/// The range [`TEMPERATURE_OPTION`] accepts, inclusive.
///
/// The manifest declares this as the `min` and `max` of a `float` option, with
/// a `step`, which is what makes it a slider the daemon bounds — so a mistyped
/// `0.09` never reaches a request as though the backend had agreed to it. It
/// is repeated here because a header is a wire boundary and the settings sheet
/// is not the only thing that could set one; the test below is what holds the
/// two spellings together.
///
/// The ends are where they are for a reason: under about 0.6 the talker starts
/// repeating a frame until it hits the generation cap, and over about 1.2 it
/// wanders off the text.
///
/// The manifest also declares 0.7 as the option's `default`, because a slider
/// always rests somewhere and that position has to mean something: an option
/// with no default would show the user 0.6 while the model spoke at 0.7. It
/// restates what [`GenerationConfig`] defaults to, which is a second place for
/// one number to live — the test below is what keeps them the same number.
pub const TEMPERATURE_RANGE: (f32, f32) = (0.6, 1.2);

/// The temperature an option value asks for, or `None` to leave the
/// default.
///
/// The daemon holds the slider and refuses to store anything outside
/// [`TEMPERATURE_RANGE`], so in practice this sees a number in that range or
/// nothing at all. It checks anyway: a header is a wire boundary, a temperature
/// of zero is a division by zero in the sampler, and a large one is a request
/// that never terminates.
#[must_use]
pub fn temperature_option(value: Option<&str>) -> Option<f32> {
    let value = value.map(str::trim).filter(|v| !v.is_empty())?;
    let (low, high) = TEMPERATURE_RANGE;
    match value.parse::<f32>() {
        Ok(t) if (low..=high).contains(&t) => Some(t),
        _ => {
            log::warn!(
                "ignoring the {TEMPERATURE_OPTION} option {value:?}: it is not a number in \
                 {low}..={high}"
            );
            None
        }
    }
}

/// How many seconds of speech `frames` is, at `per_second` frames per second.
///
/// The cast is exact for every count this can be handed: the talker is capped
/// at [`MAX_NEW_TOKENS`] frames, four orders of magnitude below where an `f64`
/// starts losing integers.
#[allow(clippy::cast_precision_loss)]
fn seconds_of(frames: usize, per_second: f64) -> f64 {
    frames as f64 / per_second
}

/// Which family a checkpoint belongs to, from its `tts_model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Nine predefined speakers, optionally steered by an instruction.
    CustomVoice,
    /// No speakers; the voice is built from a natural-language description.
    VoiceDesign,
    /// No speakers either; the voice is cloned from a recording the daemon
    /// registers over `POST /v1/voices`.
    Base,
}

impl Kind {
    /// Whether a request without instructions needs a tone, and gets one: a speaker's voice, on a
    /// checkpoint that follows instructions.
    fn takes_a_tone(self, ignores_instructions: bool) -> bool {
        self == Self::CustomVoice && !ignores_instructions
    }

    fn parse(model_type: &str) -> Result<Self> {
        match model_type {
            "custom_voice" => Ok(Self::CustomVoice),
            "voice_design" => Ok(Self::VoiceDesign),
            "base" => Ok(Self::Base),
            other => bail!("unsupported checkpoint type {other:?}"),
        }
    }
}

/// What a request's `voice` resolved to, in the terms the model conditions on.
///
/// The three shapes the protocol defines do not map one to one onto the three
/// checkpoint families — a described voice is carried as an instruction, not as
/// a voice — so this is the vocabulary in between.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Conditioning {
    /// Nothing: the checkpoint speaks in whatever voice it defaults to.
    None,
    /// One of the checkpoint's predefined speakers.
    Speaker(String),
    /// A description, which reaches the model as an instruction rather than as
    /// a voice.
    Description(String),
    /// A voice registered over `POST /v1/voices`, by the uuid of its wire id.
    Cloned(String),
}

/// What a validated request carries into synthesis.
///
/// Built by [`QwenTts::prepare`] before the response status line is sent, so a
/// bad voice or language is still a `400` rather than an error frame inside an
/// otherwise successful stream.
#[derive(Debug, Clone)]
pub struct Prepared {
    input_ids: Vec<u32>,
    instruct_ids: Option<Vec<u32>>,
    language: String,
    voice: Conditioning,
    text_chars: u32,
    /// The frames the reading may take, see [`frame_limit`].
    max_frames: usize,
    /// The sampling temperature this request asked for, or `None` to keep the
    /// default. Resolved with the rest of the request rather than read on
    /// the model thread, where the headers it came from are already gone.
    temperature: Option<f32>,
}

impl Prepared {
    /// Length of the request text in characters, for the alignment mark.
    ///
    /// Counted here rather than by the caller so the span a mark reports is
    /// measured against the same text that was tokenized.
    #[must_use]
    pub fn text_chars(&self) -> u32 {
        self.text_chars
    }
}

/// Why a request cannot be synthesized, in the daemon's own vocabulary.
#[derive(Debug)]
pub enum RequestError {
    /// The voice is not one this checkpoint can resolve.
    UnknownVoice(String),
    /// The language is not one this checkpoint speaks.
    UnsupportedLanguage(String),
    /// The text could not be tokenized.
    Tokenize(String),
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownVoice(m) | Self::UnsupportedLanguage(m) | Self::Tokenize(m) => {
                f.write_str(m)
            }
        }
    }
}

/// How a synthesis ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The talker emitted end-of-speech, or found none and was ended, see [`frame_limit`].
    Finished,
    /// The caller asked to stop — a cancel, or the daemon hanging up.
    Stopped,
}

/// A cloned voice, derived once from its reference clip and held for the life
/// of the loaded model.
///
/// Both halves come from the same recording. The embedding is what the talker
/// is conditioned on; the codes and the transcript are the in-context example
/// the reference implementation also feeds it when it has the words. The
/// embedding is a tensor, so this — and the model it belongs to — never leaves
/// the model thread.
struct RegisteredVoice {
    embedding: Tensor<1>,
    /// The reference clip as codec frames, with the tokens of its transcript.
    /// `None` when the clip was registered without one.
    icl: Option<(Vec<u32>, Vec<u32>)>,
}

/// A loaded Qwen TTS checkpoint and the codec that turns its frames into audio.
pub struct QwenTts {
    talker: Talker,
    speech_tokenizer: SpeechTokenizer,
    tokenizer: Tokenizer,
    kind: Kind,
    /// `true` for the 0.6B checkpoints, which ignore an instruction.
    ignores_instructions: bool,
    speakers: Vec<String>,
    default_speaker: Option<String>,
    device_name: &'static str,
    sample_rate: u32,
    /// Codec frames generated per second of speech, computed from the codec
    /// that was actually mapped rather than assumed from the generation.
    frames_per_second: f64,
    /// Cloned voices the daemon has registered against this load, keyed by the
    /// uuid of their wire id. Empty for every checkpoint but a Base one, and
    /// deliberately not persisted: the daemon re-registers after every load.
    /// What *is* persisted is the expensive half of each registration — see
    /// [`crate::voice_cache`] — so re-registering is a file read.
    voices: HashMap<String, RegisteredVoice>,
    /// The checkpoint's name, which every derived voice artifact is keyed on:
    /// the embedding comes from this checkpoint's speaker encoder and means
    /// nothing to another.
    model_name: String,
    /// Where to rebuild a cached embedding, and in which dtype. Held rather
    /// than recomputed so the rule that picked them at load cannot drift from
    /// the one that reads them back.
    device: Device,
    dtype: DType,
    /// Whether the weights are zeros, as a kernel build makes them: nothing it
    /// derives is kept, since it describes no checkpoint.
    zeroed: bool,
}

// The model has no `Debug` worth printing and `Tokenizer` has none at all, so
// this is written by hand. The heavy fields are named as opaque rather than
// omitted: a `Debug` that silently drops a field misrepresents the value.
impl std::fmt::Debug for QwenTts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QwenTts")
            .field("talker", &"<qwen3::model::Qwen3Tts>")
            .field("speech_tokenizer", &"<qwen3::speech_tokenizer>")
            .field("tokenizer", &"<tokenizers::Tokenizer>")
            .field("kind", &self.kind)
            .field("ignores_instructions", &self.ignores_instructions)
            .field("speakers", &self.speakers)
            .field("default_speaker", &self.default_speaker)
            .field("device_name", &self.device_name)
            .field("sample_rate", &self.sample_rate)
            .field("frames_per_second", &self.frames_per_second)
            // The voices themselves are tensors with nothing printable in them;
            // which ids are held is the part worth seeing.
            .field("voices", &self.voices.keys())
            .field("model_name", &self.model_name)
            .field("device", &self.device)
            .field("dtype", &self.dtype)
            .field("zeroed", &self.zeroed)
            .finish()
    }
}

/// The accelerator this build was compiled for, as the manifest names it.
///
/// One build serves one accelerator: Burn's backends are cargo features, and
/// the asset that carries this binary declares the matching `accel`. The
/// constant is what `GET /v1/status` reports and what the mismatch warning in
/// [`select_device`] compares against, and what `--built-for` prints.
pub const BUILT_FOR: &str = if cfg!(feature = "cuda") {
    "cuda"
} else if cfg!(feature = "rocm") {
    "rocm"
} else if cfg!(feature = "vulkan") {
    "vulkan"
} else if cfg!(feature = "metal") {
    "metal"
} else if cfg!(feature = "wgpu") {
    "wgpu"
} else {
    "cpu"
};

/// Whether [`BUILT_FOR`] is a GPU, which decides the talker's dtype.
const ON_GPU: bool = cfg!(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal",
    feature = "wgpu"
));

/// Whether this build compiles its kernels at runtime, through `CubeCL`,
/// which is what makes a first load an initial setup. Every GPU build does;
/// the `flex` CPU backend the tests run on does not.
const BUILDS_KERNELS: bool = ON_GPU;

/// The entries a first load's warm-up writes to the kernel cache, tuning
/// results and compiled kernels both, on each accelerator from an empty cache;
/// a kernel build writes as many. Where they were counted is in
/// `docs/port-notes.md`. The generic `wgpu` is taken to be Vulkan. A card that
/// tunes more candidates writes more. Only the pace of the bar
/// rides on it: past the estimate it slows down short of the end rather than
/// stopping, see `progress::estimate`, and a checkpoint that writes fewer ends
/// its step early.
const WARM_UP_CACHE_ENTRIES: u64 = if !BUILDS_KERNELS {
    0
} else if cfg!(feature = "metal") {
    822
} else if cfg!(any(feature = "vulkan", feature = "wgpu")) {
    1409
} else if cfg!(feature = "rocm") {
    1226
} else {
    4624
};

/// Layers of the talker, and of its code predictor, that a kernel build keeps,
/// see [`QwenTts::build_kernels`], and the talker's a warm-up runs its larger
/// caches on: two, so that what runs between one layer and the next is there
/// too.
const BUILD_LAYERS: usize = 2;

/// The units of work a warm-up in `phase` is expected to do, which is what
/// its progress is measured against: the entries it writes to the kernel
/// cache, and one per frame it generates — every rung of the ladder, and on
/// an initial setup the deep pass after it, both counted as far as their
/// caps. Frames are what keep a warm load's bar moving, since it finds every
/// kernel cached.
fn warm_up_work(phase: Phase) -> u64 {
    let ladder = WARM_UP_LENGTHS.len() * (STREAM_CHUNK_FRAMES + 1);
    // The cloned voices' rungs only count for a checkpoint that clones; one
    // that does not ends its step that much early.
    let lengths = WARM_UP_PREFIX_ROWS.len()
        + WARM_UP_LONG_TEXTS.len() * (STREAM_CHUNK_FRAMES + 1)
        + (WARM_UP_CAPACITIES.len() + ICL_WARM_UP.len()) * (CAPACITY_WARM_UP_FRAMES + 1);
    match phase {
        Phase::InitialSetup => {
            WARM_UP_CACHE_ENTRIES + (ladder + lengths + DEEP_WARM_UP_FRAMES + 1) as u64
        }
        Phase::Loading => ladder as u64,
    }
}

/// The type the talker computes in on `device`.
///
/// A half-width type halves the talker's weights and its bandwidth on a GPU.
/// On the CPU it is slower than f32 rather than faster.
///
/// bf16 is what the checkpoints were trained in, and CUDA gets it. Nothing
/// else does, whatever the device reports, because CubeCL cannot compile it
/// there. On Vulkan the SPIR-V extension for bf16 allows no arithmetic on it,
/// yet CubeCL emits some. On ROCm CubeCL compiles through LLVM, and its
/// lowering has no bf16 type at all, whatever the card. Metal's backend reports
/// no bf16.
///
/// Those get f16 instead, whose range holds the talker's activations. A device
/// that computes in neither type gets f32. The evidence for both is in
/// `docs/port-notes.md`.
fn talker_dtype(device: &Device) -> DType {
    let half = if BUILT_FOR == "cuda" {
        DType::BF16
    } else {
        DType::F16
    };
    if ON_GPU && device.supports_dtype(half) {
        half
    } else {
        DType::F32
    }
}

/// The device this build runs on, and the name to report for it.
///
/// The daemon sends the accelerator the *installed asset* targets, and it is
/// absent when the daemon has no record of one — an install from a local
/// directory, for instance. Either way the answer is the same: a build has
/// exactly one backend compiled into it, so the request is a cross-check
/// rather than a choice, and a mismatch is worth a line in the log because it
/// means the wrong asset was installed for the host.
fn select_device(requested: Option<&str>) -> (Device, &'static str) {
    if let Some(d) = requested.map(str::trim).filter(|s| !s.is_empty())
        && !d.eq_ignore_ascii_case(BUILT_FOR)
    {
        log::warn!(
            "the daemon asked for {d:?} but this build only has {BUILT_FOR}; using {BUILT_FOR}"
        );
    }
    // One arm per backend, in the order a build that somehow enabled several
    // would prefer them. The cascade mirrors Burn's own example: cargo
    // features are additive, so the arms have to exclude each other by hand.
    #[cfg(feature = "cuda")]
    return (Device::cuda(0), "cuda");
    #[cfg(all(not(feature = "cuda"), feature = "rocm"))]
    return (Device::rocm(0), "rocm");
    #[cfg(all(not(feature = "cuda"), not(feature = "rocm"), feature = "vulkan"))]
    return (
        Device::vulkan(burn::prelude::DeviceKind::DefaultDevice),
        "vulkan",
    );
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        feature = "metal"
    ))]
    return (Device::metal(), "metal");
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "metal"),
        feature = "wgpu"
    ))]
    return (
        Device::wgpu(burn::prelude::DeviceKind::DefaultDevice),
        "wgpu",
    );
    // The backend the tests run on, which no release carries.
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "metal"),
        not(feature = "wgpu"),
        feature = "flex"
    ))]
    return (Device::flex(), "cpu");
    #[cfg(not(any(
        feature = "cuda",
        feature = "rocm",
        feature = "vulkan",
        feature = "metal",
        feature = "wgpu",
        feature = "flex"
    )))]
    compile_error!(
        "build with one accelerator: `--features cuda`, `rocm`, `vulkan` or `metal` \
         (`flex` is the tests' CPU backend)"
    );
}

/// The most memory one of `CubeCL`'s throughput probes may take. Without a bound
/// a first load's bandwidth probes allocate two buffers of 1 GiB each on top of
/// the model.
const MAX_PROBE_BYTES: u64 = 128 * 1024 * 1024;

/// The most scratch a tune reads before each timing, to clear the GPU's
/// last-level cache. No GPU runtime reports that cache's size, so without a
/// bound the read is 256 MiB, held on top of the model while a first load
/// tunes. 64 MiB is still more than the last-level cache of most GPUs.
const MAX_COLD_READ_BYTES: u64 = 64 * 1024 * 1024;

/// The most memory an attention candidate may ask for its partial results and
/// still be raced. An attention split along its keys keeps one for each split,
/// and a tune holds enough for the largest candidate it races.
const MAX_WORKSPACE_BYTES: u64 = 80 * 1024 * 1024;

/// The stack a CUDA thread keeps, and the most a raced candidate may spill to
/// it. The driver reserves the stack for every thread the GPU can hold: its
/// own default, 1 KiB, takes 123 MiB of an RTX 3090. A kernel that needs more
/// raises it when it launches, and a memory cleanup lowers it again.
const MIN_STACK_BYTES: u64 = 32;

/// Point `CubeCL`'s kernel cache at the directory the daemon granted, and bound
/// the memory its tuning takes.
///
/// `CubeCL` compiles every kernel it meets at runtime — a few hundred of them,
/// about twenty seconds — and keeps them on disk so only the first run of a
/// build pays. Left to itself it would write under `$HOME`, which the sandbox
/// mounts read-only, so it would recompile on every load. The daemon hands
/// over a writable directory for exactly this; see `SUPER_VOICE_BACKEND_CACHE_DIR`
/// in the subprocess protocol.
///
/// Must run before the first device is created, because the configuration is
/// frozen the first time anything reads it. A backend spawned by an older
/// daemon gets no such directory and keeps `CubeCL`'s own default.
pub fn configure_kernel_cache(cache_dir: Option<&Path>) {
    use burn::cubecl::config::{CacheConfig, CubeClRuntimeConfig, RuntimeConfig};

    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.compilation.cache = true;
    // What a first load's tuning may hold on top of the model. The
    // environment's own values, read above, win:
    // CUBECL_THROUGHPUT_PROBE_MAX_BYTES, CUBECL_AUTOTUNE_COLD_READ_MAX_BYTES,
    // CUBECL_AUTOTUNE_WORKSPACE_MAX_BYTES, CUBECL_MIN_STACK_BYTES and
    // CUBECL_MAX_RACED_SPILL_BYTES.
    config
        .throughput
        .max_probe_bytes
        .get_or_insert(MAX_PROBE_BYTES);
    config
        .autotune
        .max_cold_read_bytes
        .get_or_insert(MAX_COLD_READ_BYTES);
    config
        .autotune
        .max_workspace_bytes
        .get_or_insert(MAX_WORKSPACE_BYTES);
    if cfg!(feature = "cuda") {
        // One attention candidate spills 6984 bytes a thread: launching it in
        // a race would take 840 MiB of an RTX 3090.
        config
            .compilation
            .min_stack_bytes
            .get_or_insert(MIN_STACK_BYTES);
        config
            .compilation
            .max_raced_spill_bytes
            .get_or_insert(MIN_STACK_BYTES);
    }
    if let Some(dir) = cache_dir {
        config.environment.path = CacheConfig::Directory(dir.to_path_buf());
        let _ = CACHE_DIR.set(dir.to_path_buf());
    }
    // `false` means something already read the configuration and this call is
    // too late to matter. Nothing in this backend touches a device before
    // `main` calls this, so it is a guard rather than a case to handle.
    if !CubeClRuntimeConfig::try_set(config) {
        log::warn!("the CubeCL configuration was already read; the kernel cache keeps its default");
    }
}

/// Where `CubeCL` keeps this backend's kernels, when the daemon grants a place.
static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Where a load or a kernel build records that `model` finished a warm-up with
/// this build, so that the next load of it is not an initial setup. It sits
/// beside the kernels it vouches for, so clearing the cache clears it too.
/// Without a cache directory there is none, and every load is an initial
/// setup, since every load compiles everything.
///
/// Named by the binary's build ID, which is what `CubeCL` keys its compiled
/// kernels on: any rebuild, a release that keeps its version included,
/// recompiles all of them, and should say so. Without a build ID the crate
/// version stands in; every release asset has one, the GNU build ID on Linux
/// and `LC_UUID` on macOS.
fn warm_marker(model: &str) -> Option<PathBuf> {
    let build = buildid::build_id().map_or_else(
        || env!("CARGO_PKG_VERSION").to_string(),
        |id| {
            id.iter().fold(String::new(), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            })
        },
    );
    CACHE_DIR.get().map(|dir| {
        dir.join("qwen-warm")
            .join(format!("{model}-{BUILT_FOR}-{build}"))
    })
}

/// Writes `marker`, if there is one, recording a finished warm-up.
fn mark_warm(marker: Option<&Path>) {
    let Some(marker) = marker else {
        return;
    };
    let written = marker
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(marker, b""));
    if let Err(e) = written {
        log::warn!("could not mark {} warm: {e}", marker.display());
    }
}

/// A checkpoint as its two configuration files describe it: everything about
/// it but its weights and its tokenizer.
struct Checkpoint {
    config: Config,
    speech_tokenizer: SpeechTokenizerConfig,
    kind: Kind,
}

impl Checkpoint {
    fn read(dir: &Path) -> Result<Self> {
        let config_file = model_file(dir, "config.json")?;
        let st_config_file = model_file(dir, "speech_tokenizer/config.json")?;
        let config: Config = serde_json::from_slice(&std::fs::read(&config_file)?)
            .with_context(|| format!("parsing {}", config_file.display()))?;
        let speech_tokenizer: SpeechTokenizerConfig =
            serde_json::from_slice(&std::fs::read(&st_config_file)?)
                .with_context(|| format!("parsing {}", st_config_file.display()))?;
        let kind = Kind::parse(&config.tts_model_type)?;
        Ok(Self {
            config,
            speech_tokenizer,
            kind,
        })
    }
}

fn read_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let file = model_file(dir, "tokenizer.json")?;
    Tokenizer::from_file(&file).map_err(|e| anyhow!("loading {}: {e}", file.display()))
}

/// The one file layout this backend and its manifest agree on.
fn model_file(model_dir: &Path, relative: &str) -> Result<PathBuf> {
    let path = model_dir.join(relative);
    if !path.is_file() {
        bail!(
            "{} is missing; the daemon downloads it from `[[models.files]]` before loading",
            path.display()
        );
    }
    Ok(path)
}

impl QwenTts {
    /// Load a checkpoint from a backend directory, then warm it up, reporting
    /// how far it has got into `report` as it goes.
    ///
    /// # Errors
    /// Returns an error if a declared file is missing, the checkpoint is of a
    /// family this backend does not serve, or the weights cannot be mapped.
    pub fn load(
        backend_dir: &Path,
        model_name: &str,
        device: Option<&str>,
        report: &(dyn Fn(Report) + Sync),
    ) -> Result<Self> {
        // A build without kernels to compile has no initial setup to tell
        // apart: every one of its loads is the same.
        let marker = BUILDS_KERNELS.then(|| warm_marker(model_name)).flatten();
        let phase = if !BUILDS_KERNELS || marker.as_ref().is_some_and(|m| m.exists()) {
            Phase::Loading
        } else {
            Phase::InitialSetup
        };
        let tracker = Tracker::new(phase, report);
        let (model, warmed) = std::thread::scope(|scope| {
            scope.spawn(|| tracker.run());
            // Stops the sampler however this ends, a panic included: the
            // scope waits for it before it lets a panic through.
            let _finish = Finish(&tracker);
            let mut model = Self::load_weights(backend_dir, model_name, device, phase, &tracker)?;
            crate::vram::report(&model.device, "weights loaded", false);
            let step = match phase {
                Phase::InitialSetup => Step::BuildingKernels,
                Phase::Loading => Step::WarmingUp,
            };
            let frames = Arc::new(AtomicU64::new(0));
            let entries = crate::progress::cache_entries();
            tracker.enter(
                step,
                Measure::warm_up(Arc::clone(&frames), warm_up_work(phase)),
            );
            let warmed = model.warm_up(&frames, phase == Phase::InitialSetup);
            // What `WARM_UP_CACHE_ENTRIES` and `warm_up_work` estimate, for
            // checking them against a card they were not measured on.
            log::info!(
                "the warm-up wrote {} kernel-cache entries and generated {} frames, \
                 against {} units expected",
                crate::progress::cache_entries().saturating_sub(entries),
                frames.load(Ordering::Relaxed),
                warm_up_work(phase)
            );
            crate::vram::report(&model.device, "warm-up done", false);
            model.release_memory();
            crate::vram::report(&model.device, "after the warm-up's cleanup", false);
            anyhow::Ok((model, warmed))
        })?;
        if warmed {
            mark_warm(marker.as_deref());
        }
        Ok(model)
    }

    /// Compile and tune the kernels a load of `model_name` needs, from its
    /// configuration files and its tokenizer alone, so that they can be built
    /// while its weights are still on their way.
    ///
    /// The kernels depend on the shapes, dtypes and layouts the model runs at,
    /// not on its weights, so this runs the load's warm-up on a model whose
    /// weights are zeros. Every layer of the talker runs the same kernels at the
    /// same shapes, and so does every layer of the code predictor, so it keeps
    /// [`BUILD_LAYERS`] of each. The codec keeps all of its layers: how many it
    /// stacks sets how much context a streamed decode carries, and so the shape
    /// of every decode. A later load of the model then finds the kernels cached
    /// and is not an initial setup. The memory is handed back before this
    /// returns, so the load that follows has the device to itself.
    ///
    /// A build without kernels to compile reads the files and stops there.
    ///
    /// # Errors
    /// Returns an error if a file it reads is missing or malformed, the
    /// checkpoint is of a family this backend does not serve, or the warm-up
    /// does not run to the end.
    pub fn build_kernels(
        backend_dir: &Path,
        model_name: &str,
        device: Option<&str>,
        report: &(dyn Fn(Report) + Sync),
    ) -> Result<()> {
        let dir = backend_dir.join("models").join(model_name);
        let mut checkpoint = Checkpoint::read(&dir)?;
        let tokenizer = read_tokenizer(&dir)?;
        if !BUILDS_KERNELS {
            return Ok(());
        }
        let talker = &mut checkpoint.config.talker_config;
        talker.num_hidden_layers = talker.num_hidden_layers.min(BUILD_LAYERS);
        let predictor = &mut talker.code_predictor_config;
        predictor.num_hidden_layers = predictor.num_hidden_layers.min(BUILD_LAYERS);

        let (device, device_name) = select_device(device);
        let dtype = talker_dtype(&device);
        log::info!(
            "building the kernels of {model_name} on {device_name} ({dtype:?}) from {}",
            dir.display()
        );
        let tracker = Tracker::new(Phase::InitialSetup, report);
        let warmed = std::thread::scope(|scope| {
            scope.spawn(|| tracker.run());
            let _finish = Finish(&tracker);
            let frames = Arc::new(AtomicU64::new(0));
            let entries = crate::progress::cache_entries();
            tracker.enter(
                Step::BuildingKernels,
                Measure::warm_up(Arc::clone(&frames), warm_up_work(Phase::InitialSetup)),
            );
            let talker = Talker::zeroed(&checkpoint.config, dtype, &device)
                .map_err(|e| anyhow!("building a zeroed talker: {e}"))?;
            let speech_tokenizer = SpeechTokenizer::zeroed(
                &checkpoint.speech_tokenizer,
                &device,
                checkpoint.kind == Kind::Base,
            )
            .map_err(|e| anyhow!("building a zeroed codec: {e}"))?;
            let mut model = Self::assemble(
                &checkpoint,
                talker,
                speech_tokenizer,
                tokenizer,
                model_name,
                (device.clone(), device_name),
                dtype,
            )?;
            model.zeroed = true;
            let warmed = model.warm_up(&frames, true);
            log::info!(
                "the kernel build wrote {} kernel-cache entries and generated {} frames, \
                 against {} units expected",
                crate::progress::cache_entries().saturating_sub(entries),
                frames.load(Ordering::Relaxed),
                warm_up_work(Phase::InitialSetup)
            );
            anyhow::Ok(warmed)
        });
        // The model is gone by now, so this hands back all of it.
        device.memory_cleanup();
        if let Err(e) = device.sync() {
            log::warn!("syncing the device after building the kernels failed: {e}");
        }
        if !warmed? {
            bail!("the warm-up did not run to the end");
        }
        mark_warm(warm_marker(model_name).as_deref());
        Ok(())
    }

    /// Whether a load of `model_name` would find its kernels built by this
    /// build. Never, on a build without kernels to compile.
    #[must_use]
    pub fn kernels_built(model_name: &str) -> bool {
        BUILDS_KERNELS && warm_marker(model_name).is_some_and(|marker| marker.exists())
    }

    /// The part of [`Self::load`] before the warm-up, under its tracker.
    fn load_weights(
        backend_dir: &Path,
        model_name: &str,
        device: Option<&str>,
        phase: Phase,
        tracker: &Tracker<'_>,
    ) -> Result<Self> {
        let dir = backend_dir.join("models").join(model_name);
        let checkpoint = Checkpoint::read(&dir)?;
        // A checkpoint published as GGUF files, the talker and its `mmproj`, when the
        // directory holds them; its `model.safetensors` otherwise.
        let gguf_files = crate::qwen3::gguf::files_in(&dir)
            .with_context(|| format!("listing {}", dir.display()))?;
        if !gguf_files.is_empty() {
            return Self::load_gguf(&checkpoint, &gguf_files, model_name, device, phase, tracker);
        }
        let weights_file = model_file(&dir, "model.safetensors")?;
        let st_weights_file = model_file(&dir, "speech_tokenizer/model.safetensors")?;

        let (device, device_name) = select_device(device);
        let dtype = talker_dtype(&device);
        log::info!(
            "loading {model_name} on {device_name} ({dtype:?}) from {} ({phase:?})",
            dir.display()
        );
        let total = [&weights_file, &st_weights_file]
            .into_iter()
            .try_fold(0, |sum, file| {
                std::fs::metadata(file).map(|m| sum + m.len())
            })?;
        let read = Arc::new(AtomicU64::new(0));
        tracker.enter(
            Step::LoadingWeights,
            Measure::Bytes {
                read: Arc::clone(&read),
                total,
            },
        );

        let tokenizer = read_tokenizer(&dir)?;

        let started = std::time::Instant::now();
        // The talker's blocks sit beside the compiled kernels, which clearing the cache clears
        // too: about a gigabyte for the 1.7B checkpoints, which spares each load after the
        // first the 15 to 20 seconds quantizing them takes.
        let blocks_dir = CACHE_DIR.get().map(|dir| dir.join("qwen-blocks"));
        let talker = Talker::load(
            &checkpoint.config,
            &weights_file,
            dtype,
            &device,
            &read,
            blocks_dir.as_deref(),
        )
        .map_err(|e| anyhow!("building the talker from {}: {e}", weights_file.display()))?;
        log::info!(
            "the talker's weights, {:?}, loaded in {:.1?}",
            crate::qwen3::precision(&device).map_err(|e| anyhow!(e))?,
            started.elapsed()
        );

        // The codec runs in f32 whatever the talker's dtype: it is a small part
        // of the compute and the decoder is where audible artefacts would show.
        // Its convolutions are the exception on Vulkan, see `assemble`.
        //
        // The Base checkpoints also need the codec's *encoder*, to turn a
        // cloning reference into the codes an in-context example is made of.
        // Only they: it is weights and load time no other family would use.
        let st_config = &checkpoint.speech_tokenizer;
        let speech_tokenizer = if checkpoint.kind == Kind::Base {
            SpeechTokenizer::load_with_encoder(st_config, &st_weights_file, &device, &read)
        } else {
            SpeechTokenizer::load(st_config, &st_weights_file, &device, &read)
        }
        .map_err(|e| anyhow!("building the codec from {}: {e}", st_weights_file.display()))?;

        let model = Self::assemble(
            &checkpoint,
            talker,
            speech_tokenizer,
            tokenizer,
            model_name,
            (device, device_name),
            dtype,
        )?;
        log::info!(
            "loaded: {:?}, {} speakers, {} languages, {} Hz, {} frames/s",
            model.kind,
            model.speakers.len(),
            model.talker.supported_languages().len(),
            model.sample_rate,
            model.frames_per_second
        );
        Ok(model)
    }

    /// [`Self::load_weights`] for a checkpoint published as GGUF `files`, see
    /// [`crate::qwen3::gguf`].
    fn load_gguf(
        checkpoint: &Checkpoint,
        files: &[PathBuf],
        model_name: &str,
        device: Option<&str>,
        phase: Phase,
        tracker: &Tracker<'_>,
    ) -> Result<Self> {
        let dir = files[0].parent().unwrap_or(Path::new("."));
        let (device, device_name) = select_device(device);
        let dtype = talker_dtype(&device);
        log::info!("loading {model_name} on {device_name} ({dtype:?}) from {files:?} ({phase:?})");
        let read = Arc::new(AtomicU64::new(0));
        tracker.enter(
            Step::LoadingWeights,
            Measure::Bytes {
                read: Arc::clone(&read),
                total: crate::qwen3::gguf::GgufCheckpoint::bytes(files)?,
            },
        );
        let tokenizer = read_tokenizer(dir)?;
        let started = std::time::Instant::now();
        let source = Arc::new(
            crate::qwen3::gguf::GgufCheckpoint::open(
                files,
                &checkpoint.config,
                &checkpoint.speech_tokenizer,
                &read,
            )
            .map_err(|e| anyhow!("opening {files:?}: {e}"))?,
        );
        let talker = Talker::load_gguf(&checkpoint.config, &source, dtype, &device, &read)
            .map_err(|e| anyhow!("building the talker from {files:?}: {e}"))?;
        crate::vram::report(&device, "talker loaded", false);
        log::info!(
            "the talker's weights, {:?} for what the files hold dense, loaded in {:.1?}",
            crate::qwen3::precision(&device).map_err(|e| anyhow!(e))?,
            started.elapsed()
        );
        // A Base checkpoint's codec encoder, as from safetensors.
        let speech_tokenizer = SpeechTokenizer::load_gguf(
            &checkpoint.speech_tokenizer,
            &source,
            &device,
            checkpoint.kind == Kind::Base,
        )
        .map_err(|e| anyhow!("building the codec from {files:?}: {e}"))?;
        let model = Self::assemble(
            checkpoint,
            talker,
            speech_tokenizer,
            tokenizer,
            model_name,
            (device, device_name),
            dtype,
        )?;
        log::info!(
            "loaded: {:?}, {} speakers, {} languages, {} Hz, {} frames/s",
            model.kind,
            model.speakers.len(),
            model.talker.supported_languages().len(),
            model.sample_rate,
            model.frames_per_second
        );
        Ok(model)
    }

    /// The model around a talker and a codec, loaded or zeroed: what
    /// [`Self::load`] and [`Self::build_kernels`] both run.
    fn assemble(
        checkpoint: &Checkpoint,
        mut talker: Talker,
        mut speech_tokenizer: SpeechTokenizer,
        tokenizer: Tokenizer,
        model_name: &str,
        (device, device_name): (Device, &'static str),
        dtype: DType,
    ) -> Result<Self> {
        let kind = checkpoint.kind;
        // The 0.6B checkpoints were not trained on instructions; the reference
        // implementation drops them, and so does this.
        let ignores_instructions = checkpoint.config.tts_model_size == "0b6";
        // Replay the forward passes as captured graphs instead of walking the
        // operations again per frame: one driver call per pass rather than a
        // few hundred, which is most of the difference between this backend and
        // real time. Falls back to running eagerly on a device that cannot
        // capture, so it is safe to ask for unconditionally.
        talker.enable_talker_graphs();
        talker.enable_code_predictor_graphs();
        // On Vulkan the decoder's convolutions run in f16 as the talker does,
        // or the codec alone runs slower than real time. See
        // `SpeechTokenizer::convolve_in` for what that costs.
        if matches!(BUILT_FOR, "vulkan" | "wgpu") && dtype == DType::F16 {
            speech_tokenizer.convolve_in(DType::F16);
        }
        // A Base checkpoint whose weights carry no speaker encoder can still
        // read text, but nothing it says would be in the requested voice, and
        // the daemon would have no way to learn that except by the audio
        // sounding wrong. Refusing at load names the reason once.
        if kind == Kind::Base && !talker.has_speaker_encoder() {
            bail!(
                "this Base checkpoint ships no speaker encoder, so it cannot clone a voice \
                 from reference audio"
            );
        }

        let speakers: Vec<String> = talker
            .supported_speakers()
            .into_iter()
            .map(str::to_string)
            .collect();
        // `ryan` is the reference implementation's own default; falling back to
        // the first speaker keeps a checkpoint with a different roster working.
        let default_speaker = speakers
            .iter()
            .find(|s| s.as_str() == "ryan")
            .or_else(|| speakers.first())
            .cloned();
        let sample_rate = u32::try_from(speech_tokenizer.output_sample_rate())
            .context("the codec declares an out-of-range output sample rate")?;
        // Read from the codec rather than assumed, so a generation whose
        // tokenizer runs at another rate reports its own.
        let samples_per_frame = speech_tokenizer.samples_per_frame();
        if samples_per_frame == 0 {
            bail!("the codec declares no samples per frame");
        }
        #[allow(clippy::cast_precision_loss)]
        let frames_per_second = f64::from(sample_rate) / samples_per_frame as f64;

        Ok(Self {
            talker,
            speech_tokenizer,
            tokenizer,
            kind,
            ignores_instructions,
            speakers,
            default_speaker,
            device_name,
            sample_rate,
            frames_per_second,
            voices: HashMap::new(),
            model_name: model_name.to_string(),
            device,
            dtype,
            zeroed: false,
        })
    }

    /// The rate of the audio this model produces, in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Hand the device memory nothing holds any more back to the driver.
    ///
    /// Run when the load is done, and by the model thread once no request has
    /// come for a while. The allocator keeps the most any work has asked of
    /// it: the warm-up's buffers, and on a first load those of every candidate
    /// kernel its tuning tried. The weights live in the persistent pool,
    /// exact-fit, and nothing here touches them; the f32 convolution weights
    /// that `convolve_in` replaced with f16 copies are freed with the rest.
    ///
    /// Not after every request: a request grows its working memory back and
    /// keeps it for the next. Releasing it after each one would make every
    /// sentence of an utterance allocate it again.
    ///
    /// Synced after. On CUDA the pages are freed in stream order, into the
    /// driver's own pool, which hands them back to the system only at the next
    /// synchronization.
    pub fn release_memory(&self) {
        self.device.memory_cleanup();
        if let Err(e) = self.device.sync() {
            log::warn!("syncing the device after releasing its memory failed: {e}");
        }
    }

    /// The device the model is actually running on, as `GET /v1/status` reports it.
    #[must_use]
    pub fn device_name(&self) -> &'static str {
        self.device_name
    }

    /// Validate a request and turn it into the tokens synthesis needs.
    ///
    /// Done before the response status line is sent, so a bad voice or language
    /// is a `400` the daemon can report as such rather than an error frame in a
    /// stream that already claimed success.
    ///
    /// `configured` is what the backend's own `[[options]]` say, already
    /// resolved by [`voices::configured`]: the style the 1.7B speakers speak
    /// in, see [`asked`], and the description of a voice. That is the wording
    /// behind one voice id — [`voices::CUSTOM_VOICE_ID`] — and reaches nothing
    /// else: a request naming another design gets that design, and one naming
    /// no voice at all gets the default, not this: the daemon sends no voice
    /// when the user has stored no preference, so a typed description filling
    /// in would override the "· default" the picker is showing them.
    ///
    /// # Errors
    /// Returns [`RequestError`] when the voice or language is not one this
    /// checkpoint can resolve, or the text cannot be tokenized.
    pub fn prepare(
        &self,
        text: &str,
        voice: Requested<'_>,
        configured: Option<voices::Configured<'_>>,
        language: Option<&str>,
        instructions: Option<&str>,
        temperature: Option<f32>,
    ) -> Result<Prepared, RequestError> {
        let configured = configured.unwrap_or_default();
        // Not an error: the options are the backend's, not the model's, and a
        // user who configured a voice and then loaded a checkpoint that builds
        // none should keep the checkpoint they picked rather than lose every
        // request to a setting they cannot see from here.
        if configured.description.is_some() && self.kind != Kind::VoiceDesign {
            log::debug!("this checkpoint designs no voice; ignoring the configured description");
        }
        let language = self.resolve_language(language)?;
        let conditioning = self.resolve_voice(voice, configured.description)?;
        let description = match &conditioning {
            Conditioning::Description(d) => Some(d.as_str()),
            _ => None,
        };

        let instructions = instructions.map(str::trim).filter(|s| !s.is_empty());
        let follows = self.kind.takes_a_tone(self.ignores_instructions);
        let asked = asked(instructions, configured.style, follows);
        let directed = description.is_some() || asked.is_some();
        let instructions = tone(asked, follows);
        let instruct = match (description, instructions) {
            // A described voice and delivery guidance are one instruction to
            // the model, so they are joined rather than one being dropped.
            (Some(description), extra) => Some(prompt::join_instructions(description, extra)),
            (None, Some(extra)) if self.ignores_instructions => {
                log::info!("this checkpoint ignores instructions; dropping {extra:?}");
                None
            }
            (None, extra) => extra.map(str::to_string),
        };

        let encode = |s: &str| -> Result<Vec<u32>, RequestError> {
            self.tokenizer
                .encode(s, false)
                .map(|e| e.get_ids().to_vec())
                .map_err(|e| RequestError::Tokenize(format!("tokenizing the request: {e}")))
        };
        let input_ids = encode(&prompt::input_text(text))?;
        let max_frames = frame_limit(encode(text)?.len(), directed);
        let instruct_ids = match &instruct {
            Some(i) => Some(encode(&prompt::instruct_text(i))?),
            None => None,
        };

        Ok(Prepared {
            input_ids,
            instruct_ids,
            language,
            voice: conditioning,
            text_chars: u32::try_from(text.chars().count()).unwrap_or(u32::MAX),
            max_frames,
            temperature,
        })
    }

    /// Map a BCP-47 tag to the language name the talker conditions on.
    fn resolve_language(&self, language: Option<&str>) -> Result<String, RequestError> {
        let Some(tag) = language.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(lang::AUTO.to_string());
        };
        let name = lang::to_model_name(tag).ok_or_else(|| {
            RequestError::UnsupportedLanguage(format!("this model does not speak {tag}"))
        })?;
        // The table and the checkpoint can disagree if a future checkpoint
        // drops a language, and conditioning on a name it does not know would
        // silently pick the wrong entry.
        if name != lang::AUTO && !self.talker.supported_languages().contains(&name) {
            return Err(RequestError::UnsupportedLanguage(format!(
                "this model does not speak {tag}"
            )));
        }
        Ok(name.to_string())
    }

    /// Resolve a request voice into what this checkpoint can condition on.
    ///
    /// `configured` is the backend's configured description, which only a
    /// VoiceDesign checkpoint has anywhere to put — the other two families
    /// condition on a speaker or a clone, and handing either a description
    /// would refuse every request from a user who set the option once. Within
    /// that checkpoint it reaches exactly one id, [`voices::CUSTOM_VOICE_ID`].
    fn resolve_voice(
        &self,
        voice: Requested<'_>,
        configured: Option<&str>,
    ) -> Result<Conditioning, RequestError> {
        conditioning_for(
            self.kind,
            &self.speakers,
            self.default_speaker.as_deref(),
            &|uuid| self.voices.contains_key(uuid),
            voice,
            configured,
        )
    }

    /// Whether this checkpoint clones a voice from a recording.
    #[must_use]
    pub fn clones_voices(&self) -> bool {
        self.kind == Kind::Base
    }

    /// The sample rate a cloning reference has to arrive at.
    ///
    /// Read from the codec rather than assumed: the encoder and the speaker
    /// encoder both read the clip at the rate the checkpoint was trained on,
    /// and resampling is the daemon's job, not this backend's.
    #[must_use]
    pub fn reference_sample_rate(&self) -> u32 {
        u32::try_from(self.speech_tokenizer.input_sample_rate()).unwrap_or(u32::MAX)
    }

    /// Register a cloned voice from its reference recording, mono at
    /// [`Self::reference_sample_rate`].
    ///
    /// Derives everything the voice needs once and keys it by `uuid`, because
    /// the daemon sends one synthesis per sentence and deriving it per request
    /// would repeat this work for every sentence of a paragraph.
    ///
    /// A transcript is optional and is what separates the two ways this family
    /// clones: without one the talker is conditioned on the speaker embedding
    /// alone, with one the recording is also fed back as an in-context example,
    /// which is what the reference implementation does when it has the words.
    ///
    /// # Errors
    /// Returns an error if the checkpoint does not clone, or if deriving the
    /// embedding, encoding the recording or tokenizing the transcript fails.
    pub fn register_voice(
        &mut self,
        uuid: &str,
        transcript: Option<&str>,
        samples: &[f32],
    ) -> Result<()> {
        if !self.clones_voices() {
            bail!("this model does not clone voices");
        }
        if samples.is_empty() {
            bail!("the reference recording is empty");
        }
        let transcript = transcript.map(str::trim).filter(|t| !t.is_empty());
        let seconds = seconds_of(samples.len(), f64::from(self.reference_sample_rate()));

        // The cached half first. Deriving is expensive in a way that has
        // nothing to do with the size of what comes out: the codec encoder
        // meets the whole clip as one tensor, so every clip length is a shape
        // CubeCL has to autotune, and tuning is the slow part of meeting a new
        // shape. What it produces is a few tens of kilobytes.
        //
        // Not for a zeroed model: its embedding would be zeros, filed under the
        // checkpoint whose weights it does not have.
        let cache = crate::voice_cache::dir()
            .filter(|_| !self.zeroed)
            .map(|dir| {
                (
                    dir,
                    crate::voice_cache::key(&self.model_name, transcript, samples),
                )
            });
        if let Some((dir, key)) = cache.as_ref()
            && let Some(derived) = crate::voice_cache::load(dir, key)
        {
            let dims = [derived.embedding.len()];
            // f32 on disk whatever the talker runs in. A bf16 value is exactly
            // representable in f32, so widening to write and narrowing to read
            // gives back the bits that were there.
            let embedding = Tensor::<1>::from_data(
                burn::tensor::TensorData::new(derived.embedding, dims),
                &self.device,
            )
            .cast(self.dtype);
            log::info!("registered the voice {uuid} from {seconds:.1}s of audio, already encoded");
            self.voices.insert(
                uuid.to_string(),
                RegisteredVoice {
                    embedding,
                    icl: derived.icl,
                },
            );
            return Ok(());
        }

        let started = std::time::Instant::now();
        let embedding = self
            .talker
            .speaker_embedding(samples)
            .map_err(|e| anyhow!("deriving the speaker embedding: {e}"))?;
        let embedded = started.elapsed();
        let icl = match transcript {
            Some(transcript) => {
                let ref_codes = self
                    .speech_tokenizer
                    .encode(samples)
                    .map_err(|e| anyhow!("encoding the reference recording: {e}"))?;
                let ref_ids = self
                    .tokenizer
                    .encode(prompt::reference_text(transcript), false)
                    .map(|e| e.get_ids().to_vec())
                    .map_err(|e| anyhow!("tokenizing the reference transcript: {e}"))?;
                Some((ref_ids, ref_codes))
            }
            None => None,
        };
        // Both halves timed separately: the first registration of a clip length
        // is slow, and which half the time went to is the difference between
        // tuning the speaker encoder and tuning the codec.
        log::info!(
            "registered the voice {uuid} from {seconds:.1}s of audio{} in {:.1?} \
             (embedding {embedded:.1?})",
            if icl.is_some() {
                ", with its transcript"
            } else {
                ""
            },
            started.elapsed(),
        );

        if let Some((dir, key)) = cache.as_ref() {
            // Cloned to write: the tensor goes on to serve the voice, and the
            // widening cast is what makes the stored copy dtype-independent.
            let values = embedding
                .clone()
                .cast(DType::F32)
                .into_data()
                .try_to_vec::<f32>();
            match values {
                Ok(embedding) => crate::voice_cache::store(
                    dir,
                    key,
                    &crate::voice_cache::Derived {
                        embedding,
                        icl: icl.clone(),
                    },
                ),
                Err(e) => log::warn!("not caching the voice {uuid}: reading the embedding: {e:?}"),
            }
        }

        self.voices
            .insert(uuid.to_string(), RegisteredVoice { embedding, icl });
        Ok(())
    }

    /// Release a registered cloned voice, reporting whether it was held.
    pub fn forget_voice(&mut self, uuid: &str) -> bool {
        self.voices.remove(uuid).is_some()
    }

    /// Synthesize, calling `on_audio` with each decoded chunk of samples.
    ///
    /// `on_audio` returns `false` to stop early — a cancel, or the daemon
    /// hanging up — which ends the synthesis as [`Outcome::Stopped`] rather
    /// than as a failure. `should_continue` is checked once per generated
    /// frame, so a cancel is noticed within about 80 ms of speech rather than
    /// at the next chunk boundary.
    ///
    /// # Errors
    /// Returns an error if generation fails.
    pub fn synthesize(
        &mut self,
        prepared: &Prepared,
        should_continue: impl FnMut() -> bool,
        on_audio: impl FnMut(&[f32]) -> bool,
    ) -> Result<Outcome> {
        let limit = Some(prepared.max_frames);
        self.generate(prepared, limit, 0, should_continue, on_audio)
    }

    /// Compile and tune the kernels, so the first request does not.
    ///
    /// CubeCL compiles every GPU kernel the first time it meets one and tunes
    /// each operation against its candidates. On a cold cache that is minutes,
    /// not seconds, and it would otherwise all land on whoever sends the first
    /// request, after `GET /v1/status` has already said `ready`. Two seconds of speech are
    /// generated and thrown away here instead, which walks the talker, the code
    /// predictor, the sampler and the codec decoder, so the work happens while
    /// the daemon is still showing its loading indicator.
    ///
    /// The text is a few hundred characters rather than a word, and that
    /// matters more than it looks. CubeCL keys its autotune entries on the
    /// shape of the problem, and the prefix pass — one forward over the whole
    /// prompt, before any frame is generated — has a shape that comes from the
    /// prompt's length. Warming up on `"Hello."` tunes a shape no real request
    /// has, and the first real one then stalls before its first sound.
    ///
    /// Everything it costs is paid once per build and device: the second run
    /// reads the cache the daemon granted and this returns quickly.
    ///
    /// A failure here is logged and swallowed. The model is loaded and usable;
    /// refusing the load over a warm-up would turn a slow first request into no
    /// service at all.
    ///
    /// Counts the frames it generates into `frames`, which with the kernels it
    /// compiles and tunes is how its progress is measured, and returns whether
    /// it ran to the end.
    fn warm_up(&mut self, frames: &AtomicU64, build: bool) -> bool {
        // A Base checkpoint has no default voice to warm up with — it speaks
        // only in a voice that was registered — so one is invented here, from a
        // few seconds of synthetic sound, and released when the warm-up is
        // done. That is what lets the ladder below run at all: everything it
        // warms is a generation conditioned on an embedding, and there is no
        // embedding without a voice.
        //
        // Registered *without* a transcript, deliberately. A transcript would
        // also run the codec encoder and put the clip in the prefix as an
        // in-context example, and both of those are keyed on the length of the
        // recording — five synthetic seconds tunes shapes that nobody's actual
        // recording will reuse. That cost belongs in `POST /v1/voices`, which
        // happens once per voice and where nobody is waiting to hear speech.
        let scratch = if self.clones_voices() {
            let reference =
                warm_up_reference(self.reference_sample_rate(), WARM_UP_REFERENCE_SECONDS);
            match self.register_voice(WARM_UP_VOICE, None, &reference) {
                Ok(()) => Some(WARM_UP_VOICE),
                Err(e) => {
                    log::warn!("skipping the warm-up: {e:#}");
                    return false;
                }
            }
        } else {
            None
        };
        let warmed = self.warm_up_shapes(scratch, frames, build);
        if let Some(voice) = scratch {
            self.forget_voice(voice);
        }
        warmed
    }

    /// The warm-up itself, conditioned on `cloned` when the checkpoint needs a
    /// voice to speak at all. Counts its frames into `frames` and returns
    /// whether it ran to the end.
    fn warm_up_shapes(&mut self, cloned: Option<&str>, frames: &AtomicU64, build: bool) -> bool {
        let voice = match cloned {
            Some(uuid) => Requested::Cloned(uuid),
            None => Requested::Default,
        };
        let start = std::time::Instant::now();
        for length in WARM_UP_LENGTHS {
            let text: String = WARM_UP_TEXT.chars().take(length).collect();
            let prepared = match self.prepare(&text, voice, None, Some("en"), None, None) {
                Ok(p) => p,
                Err(e) => {
                    log::warn!("skipping the warm-up: {e}");
                    return false;
                }
            };
            // Stopped by the callback after one chunk rather than by a low
            // `max_new_tokens`: the talker's captured graph is sized from the
            // token limit, so warming up under the real one tunes the kernels a
            // real request will use. One chunk is the shortest generation that
            // still reaches the decoder.
            let mut generated = 0_usize;
            let keep_going = || {
                generated += 1;
                frames.fetch_add(1, Ordering::Relaxed);
                generated <= STREAM_CHUNK_FRAMES
            };
            if let Err(e) = self.generate(&prepared, None, 0, keep_going, |_| true) {
                log::warn!("the warm-up failed after {:.1?}: {e:#}", start.elapsed());
                return false;
            }
        }
        let ladder = start.elapsed();
        log::info!(
            "warmed {} prompt lengths up in {ladder:.1?}",
            WARM_UP_LENGTHS.len()
        );
        // Only on a load that builds the kernels: what they tune is kept with
        // the kernels, keyed on this build as the marker that says so is, and
        // a later load would spend its time reading back shapes a request at
        // them reads back on its own.
        if build {
            // The largest cache here is four times what a short request takes,
            // so these run on two layers, which take a fourteenth of it.
            let whole = self.talker.shorten_talker(BUILD_LAYERS);
            let warmed = self.warm_up_lengths(voice, frames);
            self.talker.restore_talker(whole);
            if !warmed {
                return false;
            }
            if let Some(uuid) = cloned
                && !self.warm_up_clones(uuid, frames)
            {
                return false;
            }
        }
        if ladder < DEEP_WARM_UP_THRESHOLD {
            return true;
        }
        // Cold. Generate far enough to outgrow the initial key/value cache, so
        // the doubling and the wider shapes it needs are tuned here rather than
        // inside somebody's first request.
        let deep = std::time::Instant::now();
        // The longest rung, not the shortest: a generation ends at the model's
        // end-of-speech token or at the cap below, whichever comes first, and a
        // sixty-character prompt reaches its end-of-speech in well under a
        // hundred frames — nowhere near a doubling.
        let longest = WARM_UP_LENGTHS[WARM_UP_LENGTHS.len() - 1];
        let text: String = WARM_UP_TEXT.chars().take(longest).collect();
        let Ok(prepared) = self.prepare(&text, voice, None, Some("en"), None, None) else {
            return false;
        };
        let mut generated = 0_usize;
        let keep_going = || {
            generated += 1;
            frames.fetch_add(1, Ordering::Relaxed);
            generated <= DEEP_WARM_UP_FRAMES
        };
        let outcome = self.generate(&prepared, None, 0, keep_going, |_| true);
        match outcome {
            // The frame count says which of the two ended it, and a count well
            // under the cap means this pass warmed nothing it was meant to.
            Ok(_) => {
                log::info!(
                    "warmed a long generation up in {:.1?}, {generated} frames",
                    deep.elapsed()
                );
                true
            }
            Err(e) => {
                log::warn!("the deep warm-up failed: {e:#}");
                false
            }
        }
    }

    /// The prompt lengths and cache sizes the ladder's prompts do not reach:
    /// the prefix pass at each of [`WARM_UP_PREFIX_ROWS`], a chunk of each of
    /// [`WARM_UP_LONG_TEXTS`], then a few frames at each of
    /// [`WARM_UP_CAPACITIES`]. The talker's step goes after, for the next
    /// request to size its cache from its own prompt. Counts its work into
    /// `frames` and returns whether it ran to the end.
    fn warm_up_lengths(&mut self, voice: Requested<'_>, frames: &AtomicU64) -> bool {
        let start = std::time::Instant::now();
        let generation = GenerationConfig::default();
        for rows in WARM_UP_PREFIX_ROWS {
            self.talker.warm_up_prefix(rows, &generation);
            frames.fetch_add(1, Ordering::Relaxed);
        }
        let rows = start.elapsed();
        for (language, text) in WARM_UP_LONG_TEXTS {
            let prepared = match self.prepare(text, voice, None, Some(language), None, None) {
                Ok(p) => p,
                Err(e) => {
                    log::warn!("skipping the rest of the warm-up: {e}");
                    return false;
                }
            };
            // Sized from its own prompt, as a request's is.
            self.talker.release_talker();
            let mut generated = 0_usize;
            let keep_going = || {
                generated += 1;
                frames.fetch_add(1, Ordering::Relaxed);
                generated <= STREAM_CHUNK_FRAMES
            };
            let outcome = self.generate(&prepared, None, 0, keep_going, |_| true);
            if let Err(e) = outcome {
                log::warn!("the warm-up failed on a long text: {e:#}");
                self.talker.release_talker();
                return false;
            }
        }
        let long = start.elapsed().saturating_sub(rows);
        let text: String = WARM_UP_TEXT.chars().take(WARM_UP_LENGTHS[0]).collect();
        let prepared = match self.prepare(&text, voice, None, Some("en"), None, None) {
            Ok(p) => p,
            Err(e) => {
                log::warn!("skipping the rest of the warm-up: {e}");
                return false;
            }
        };
        for capacity in WARM_UP_CAPACITIES {
            // A cache already larger would be kept, see `prepare_talker`.
            self.talker.release_talker();
            let mut generated = 0_usize;
            let keep_going = || {
                generated += 1;
                frames.fetch_add(1, Ordering::Relaxed);
                generated <= CAPACITY_WARM_UP_FRAMES
            };
            let outcome = self.generate(&prepared, None, capacity, keep_going, |_| true);
            if let Err(e) = outcome {
                log::warn!("the warm-up failed at a cache of {capacity}: {e:#}");
                self.talker.release_talker();
                return false;
            }
        }
        self.talker.release_talker();
        log::info!(
            "warmed {} prompt lengths in {rows:.1?}, {} long texts in {long:.1?} and {} cache sizes, \
             {:.1?} in all",
            WARM_UP_PREFIX_ROWS.len(),
            WARM_UP_LONG_TEXTS.len(),
            WARM_UP_CAPACITIES.len(),
            start.elapsed()
        );
        true
    }

    /// Generations in the voice `uuid` with an invented recording and
    /// transcript as its in-context example, at each of [`ICL_WARM_UP`]: what
    /// a voice registered with its transcript runs that one registered
    /// without does not. The voice goes back to having none after. Counts its
    /// frames into `frames` and returns whether it ran to the end.
    fn warm_up_clones(&mut self, uuid: &str, frames: &AtomicU64) -> bool {
        let start = std::time::Instant::now();
        let groups = self.talker.num_code_groups();
        let mut warmed = true;
        for (seconds, length) in ICL_WARM_UP {
            let transcript: String = WARM_UP_TEXT
                .chars()
                .take(seconds * ICL_WARM_UP_CHARS_PER_SECOND)
                .collect();
            let ref_ids = match self
                .tokenizer
                .encode(prompt::reference_text(&transcript), false)
            {
                Ok(e) => e.get_ids().to_vec(),
                Err(e) => {
                    log::warn!("skipping the cloned voices' warm-up: {e}");
                    warmed = false;
                    break;
                }
            };
            // Whole frames of codec code 0: only how many there are matters.
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let ref_frames = (seconds as f64 * self.frames_per_second).round() as usize;
            let Some(voice) = self.voices.get_mut(uuid) else {
                warmed = false;
                break;
            };
            voice.icl = Some((ref_ids, vec![0; ref_frames * groups]));
            let text: String = WARM_UP_TEXT.chars().take(length).collect();
            let prepared =
                match self.prepare(&text, Requested::Cloned(uuid), None, Some("en"), None, None) {
                    Ok(p) => p,
                    Err(e) => {
                        log::warn!("skipping the cloned voices' warm-up: {e}");
                        warmed = false;
                        break;
                    }
                };
            let mut generated = 0_usize;
            let keep_going = || {
                generated += 1;
                frames.fetch_add(1, Ordering::Relaxed);
                generated <= CAPACITY_WARM_UP_FRAMES
            };
            if let Err(e) = self.generate(&prepared, None, 0, keep_going, |_| true) {
                log::warn!("the warm-up failed cloning from {seconds}s: {e:#}");
                warmed = false;
                break;
            }
        }
        if let Some(voice) = self.voices.get_mut(uuid) {
            voice.icl = None;
        }
        self.talker.release_talker();
        if warmed {
            log::info!(
                "warmed {} cloned voices up in {:.1?}",
                ICL_WARM_UP.len(),
                start.elapsed()
            );
        }
        warmed
    }

    /// The generation both [`Self::synthesize`] and [`Self::warm_up`] run, with
    /// two differences between them: the frames the reading may take, see
    /// [`frame_limit`], and the least cache size, see
    /// [`GenerationConfig::min_capacity`].
    ///
    /// `None` frames is a warm-up's, which nobody listens to and whose talker
    /// may be all zeros or two layers deep: what it generates is not watched.
    fn generate(
        &mut self,
        prepared: &Prepared,
        limit: Option<usize>,
        min_capacity: usize,
        mut should_continue: impl FnMut() -> bool,
        mut on_audio: impl FnMut(&[f32]) -> bool,
    ) -> Result<Outcome> {
        let mut generation = GenerationConfig {
            max_new_tokens: MAX_NEW_TOKENS,
            seed: fresh_seed(),
            min_capacity,
            ..Default::default()
        };
        // Only the talker's own sampling. The code predictor draws the codec's
        // residual detail rather than the shape of the utterance, and the
        // reference implementation gives it its own `subtalker_temperature`;
        // moving both from one field would be a second, unasked-for change to
        // how the audio sounds.
        if let Some(temperature) = prepared.temperature {
            generation.sampling = generation.sampling.with_temperature(temperature);
        }

        let frames_per_second = self.frames_per_second;
        let sample_rate = self.sample_rate() as usize;
        // Split borrows: generation holds `&mut self.talker` while the decoder
        // holds `&mut self.speech_tokenizer` and the prompt borrows the voice
        // out of `self.voices`.
        let Self {
            talker,
            speech_tokenizer,
            voices: registry,
            ..
        } = self;
        let mut decoder = ChunkDecoder::new(speech_tokenizer);

        let mut stopped = false;
        let mut watch = Watch::new(limit);
        let mut unfinished = false;
        let mut first_sent: Option<std::time::Instant> = None;
        let frames = Self::generate_frames(
            talker,
            registry,
            prepared,
            &generation,
            |frame, undecided| {
                if !should_continue() {
                    stopped = true;
                    return Next::Stop;
                }
                decoder.push(frame);
                let next = decoder.steer(&mut watch, undecided);
                if next != Next::Go {
                    unfinished = next == Next::Stop;
                    return next;
                }
                while decoder.pending() >= STREAM_CHUNK_FRAMES
                    && is_due(
                        seconds_of(decoder.written, frames_per_second),
                        first_sent.map(|at| at.elapsed()),
                    )
                    && let Some(pcm) = decoder.chunk()
                {
                    first_sent.get_or_insert_with(std::time::Instant::now);
                    if !on_audio(&pcm) {
                        stopped = true;
                        return Next::Stop;
                    }
                }
                Next::Go
            },
        )?;
        crate::vram::report(&self.device, "frames generated", true);
        log::info!(
            "generated {} frames ({:.1}s) from seed {:#x}, undecided by {:.2} at the start and \
             {:.2} at most, {} unsure starts, drawn again {} times",
            frames.len(),
            seconds_of(frames.len(), frames_per_second),
            generation.seed,
            watch.start(),
            watch.most,
            watch.starts.len(),
            SECOND_TRIES - watch.tries
        );
        if stopped {
            return Ok(Outcome::Stopped);
        }

        crate::vram::report(&self.device, "a generation", true);
        let unfinished = unfinished || frames.len() >= MAX_NEW_TOKENS;
        if unfinished {
            // What waits and is worth hearing is still spoken, and a chunk of the rest at the
            // most, for the speech to end in a pause and not where it was cut.
            let kept = watch.sound().max(decoder.written + STREAM_CHUNK_FRAMES);
            decoder.go_back(kept);
            log::warn!(
                "no end of speech after {} frames, sound up to {}; the speech ends after {:.1}s",
                frames.len(),
                watch.sound(),
                seconds_of(decoder.frames(), frames_per_second)
            );
        }
        // What waited for its turn, and whatever is left over from the last full chunk.
        while let Some(mut pcm) = decoder.chunk() {
            if unfinished && decoder.pending() == 0 {
                pcm = end_at_a_pause(&pcm, sample_rate);
            }
            if !should_continue() || !on_audio(&pcm) {
                return Ok(Outcome::Stopped);
            }
        }
        Ok(Outcome::Finished)
    }

    /// The talker's frames for `prepared`, generated as `generation` says and each handed to
    /// `on_frame` as soon as it is available: [`Self::generate`] up to the codec.
    fn generate_frames(
        talker: &mut Talker,
        registry: &HashMap<String, RegisteredVoice>,
        prepared: &Prepared,
        generation: &GenerationConfig,
        on_frame: impl FnMut(&[u32], f32) -> Next,
    ) -> Result<Vec<Vec<u32>>> {
        let prompt = Self::talker_prompt(registry, prepared)?;
        talker
            .generate_with_callback(&prompt, generation, on_frame)
            .map_err(|e| anyhow!("generating speech: {e}"))
    }

    /// The talker's prompt for `prepared`, its cloned voice read from `registry`.
    fn talker_prompt<'a>(
        registry: &'a HashMap<String, RegisteredVoice>,
        prepared: &'a Prepared,
    ) -> Result<Prompt<'a>> {
        let cloned = match &prepared.voice {
            Conditioning::Cloned(uuid) => registry.get(uuid),
            _ => None,
        };
        let voice = match (&prepared.voice, cloned) {
            (Conditioning::Speaker(s), _) => Voice::Speaker(s),
            (Conditioning::Cloned(_), Some(v)) => Voice::Embedding(&v.embedding),
            // `prepare` resolved this id against the same registry, so getting
            // here means the voice was deleted between the two — rare, but the
            // wrong voice is worse than a refusal.
            (Conditioning::Cloned(uuid), None) => {
                bail!("the voice {uuid} was released before this request could use it")
            }
            _ => Voice::None,
        };
        let icl = cloned
            .and_then(|v| v.icl.as_ref())
            .map(|(ref_ids, ref_codes)| IclReference { ref_ids, ref_codes });
        Ok(Prompt {
            input_ids: &prepared.input_ids,
            instruct_ids: prepared.instruct_ids.as_deref(),
            language: Some(&prepared.language),
            voice,
            icl,
            // The whole text goes in the prefix — except when cloning, where
            // the reference implementation feeds it one token per frame and
            // this port follows it.
            non_streaming_mode: cloned.is_none(),
        })
    }
}

/// Decodes codec frames to audio in fixed chunks as they are generated.
///
/// Each chunk is decoded together with the frames that precede it, whose audio
/// is then discarded, so the seam between it and the last chunk is what a
/// single decode of both would have produced. The decoder says how many frames
/// make that exact — [`SpeechTokenizer::decode_context_frames`] — and it is
/// more than a stream can afford to re-decode with every chunk, so the stream
/// carries [`STREAM_CONTEXT_FRAMES`] of it, a figure set against a whole
/// decode rather than by ear: short of it, the loss sits at every seam past the
/// first and nowhere else. Every decode goes through one
/// window of [`Self::window_frames`], short chunks padded up to it, so the
/// decoder is compiled and tuned for a single shape.
struct ChunkDecoder<'a> {
    speech_tokenizer: &'a mut SpeechTokenizer,
    /// Every frame generated so far, flattened.
    codes: Vec<u32>,
    /// Codes per frame, learned from the first frame.
    num_code_groups: usize,
    /// Frames whose audio has already been handed to the caller.
    written: usize,
    /// Frames of context each decode carries, see [`stream_context_frames`].
    context_frames: usize,
    /// The one shape every decode reaches the decoder as: a full context plus a
    /// full chunk.
    ///
    /// A GPU backend compiles and tunes its kernels per shape, so a decoder fed
    /// the lengths a stream naturally produces — a chunk, then two, then three,
    /// then whatever is left over at the end — pays that cost several times an
    /// utterance on a cold cache. Padding every chunk up to one window pays it
    /// once. The decoder is causal and
    /// [`SpeechTokenizer::decode_window`] truncates the padding's samples, so
    /// the audio is unchanged.
    window_frames: usize,
}

/// The context a stream decodes each chunk behind: what the decoder asks for,
/// up to [`STREAM_CONTEXT_FRAMES`]. A decoder with no finite figure — attention
/// over the whole sequence — gets the cap too: what it loses is the same
/// distant history, and a decode from the first frame of every chunk would
/// grow with the utterance.
fn stream_context_frames(decoder: Option<usize>) -> usize {
    decoder.map_or(STREAM_CONTEXT_FRAMES, |exact| {
        exact.min(STREAM_CONTEXT_FRAMES)
    })
}

impl<'a> ChunkDecoder<'a> {
    fn new(speech_tokenizer: &'a mut SpeechTokenizer) -> Self {
        let context_frames = stream_context_frames(speech_tokenizer.decode_context_frames());
        Self {
            speech_tokenizer,
            codes: Vec::new(),
            num_code_groups: 0,
            written: 0,
            context_frames,
            window_frames: context_frames + STREAM_CHUNK_FRAMES,
        }
    }

    /// Take one generated frame.
    fn push(&mut self, frame: &[u32]) {
        if self.num_code_groups == 0 {
            self.num_code_groups = frame.len();
        }
        self.codes.extend_from_slice(frame);
    }

    /// Frames taken so far, those already decoded included.
    fn frames(&self) -> usize {
        self.codes
            .len()
            .checked_div(self.num_code_groups)
            .unwrap_or(0)
    }

    /// Frames that wait to be decoded.
    fn pending(&self) -> usize {
        self.frames() - self.written
    }

    /// Forget all but the first `kept` frames, those already decoded at the least.
    fn go_back(&mut self, kept: usize) {
        debug_assert!(kept >= self.written);
        self.codes.truncate(kept * self.num_code_groups);
    }

    /// What the generation does after the frame just taken, at which the talker was `undecided`:
    /// go on, go back to a frame the listener has not been sent yet, or stop at the limit.
    ///
    /// What was sent the listener has heard, so no reading goes back further than that.
    fn steer(&mut self, watch: &mut Watch, undecided: f32) -> Next {
        let course = watch.after_frame(undecided);
        if course == Course::Unsure {
            match watch.other_start(&self.codes) {
                OtherStart::Draw => {
                    self.go_back(1);
                    return Next::Back(1);
                }
                OtherStart::Take(codes) => {
                    let frames = codes.chunks_exact(self.num_code_groups);
                    let frames = frames.map(<[u32]>::to_vec).collect();
                    self.codes = codes;
                    return Next::Take(frames);
                }
                OtherStart::Keep => {}
            }
        }
        if matches!(course, Course::Lost | Course::Endless)
            && let Some(kept) = watch.go_back(self.written)
        {
            log::info!(
                "{course:?} after {} frames; drawn again from {kept}",
                self.frames()
            );
            self.go_back(kept);
            return Next::Back(kept);
        }
        if course == Course::Endless {
            Next::Stop
        } else {
            Next::Go
        }
    }

    /// Decode the next chunk of what waits, a shorter one when less is left.
    fn chunk(&mut self) -> Option<Vec<f32>> {
        let frames = self.frames().min(self.written + STREAM_CHUNK_FRAMES);
        if frames <= self.written {
            return None;
        }
        let (context, span) = decode_span(self.written, frames, self.context_frames);
        debug_assert!(span <= self.window_frames);
        let start = (self.written - context) * self.num_code_groups;
        let codes = &self.codes[start..frames * self.num_code_groups];
        // `decode_window` drops the context's audio itself: it was decoded only
        // so the seam between this chunk and the last one matches a single
        // decode.
        let pcm = self.speech_tokenizer.decode_window(
            codes,
            context,
            self.window_frames,
            STREAM_CHUNK_FRAMES,
        );
        self.written = frames;
        Some(pcm)
    }
}

/// Whether sound that starts `at` seconds into the speech is sent now, `since_first` after the
/// first was: the first at once, the rest [`SEND_AHEAD_SECONDS`] before a listener who began to
/// play it then comes to it.
fn is_due(at: f64, since_first: Option<std::time::Duration>) -> bool {
    since_first.is_none_or(|elapsed| at <= elapsed.as_secs_f64() + SEND_AHEAD_SECONDS)
}

/// `pcm` up to its quietest moment, faded out into it: where speech that finds no end is ended,
/// between two words rather than inside one if it has a pause.
fn end_at_a_pause(pcm: &[f32], sample_rate: usize) -> Vec<f32> {
    // The quietest 40 ms; a chunk shorter than that just fades.
    let window = (sample_rate / 25).clamp(1, pcm.len().max(1));
    let quietest = pcm
        .chunks_exact(window)
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let energy = |chunk: &[f32]| chunk.iter().map(|v| v * v).sum::<f32>();
            energy(a).total_cmp(&energy(b))
        })
        .map_or(0, |(at, _)| at);
    let mut kept = pcm[..((quietest + 1) * window).min(pcm.len())].to_vec();
    let fade = window.min(kept.len());
    let start = kept.len() - fade;
    #[allow(clippy::cast_precision_loss)]
    for (at, sample) in kept[start..].iter_mut().enumerate() {
        *sample *= 1. - (at + 1) as f32 / fade as f32;
    }
    kept
}

/// The frames one decode covers, given how many have been written, how many
/// exist and how many of context the decoder asks for: its context, and the
/// total it sees — context included.
///
/// Free of the decoder so the invariant that the total never outgrows a window
/// can be checked without one.
fn decode_span(written: usize, frames: usize, context_frames: usize) -> (usize, usize) {
    let context = usize::min(context_frames, written);
    (context, context + frames - written)
}

/// The voice-resolution matrix: every `(checkpoint family, requested voice)`
/// pair and what the model is conditioned on for it.
///
/// Free of [`QwenTts`] so the whole table is testable without a loaded
/// checkpoint — it is the part of a request most likely to be wrong and the
/// least likely to be caught by listening, since a mis-resolved voice still
/// produces confident speech. `registered` answers whether a cloned id was
/// pushed to this load; taking a predicate rather than the map keeps a test
/// from having to build a `Tensor` to name a voice.
fn conditioning_for(
    kind: Kind,
    speakers: &[String],
    default_speaker: Option<&str>,
    registered: &dyn Fn(&str) -> bool,
    voice: Requested<'_>,
    configured: Option<&str>,
) -> Result<Conditioning, RequestError> {
    match (kind, voice) {
        (Kind::CustomVoice, Requested::Speaker(s)) => {
            if speakers.iter().any(|k| k == s) {
                Ok(Conditioning::Speaker(s.to_string()))
            } else {
                Err(RequestError::UnknownVoice(format!(
                    "unknown voice {s}; this model has {}",
                    speakers.join(", ")
                )))
            }
        }
        (Kind::CustomVoice, Requested::Default) => Ok(default_speaker
            .map(str::to_string)
            .map_or(Conditioning::None, Conditioning::Speaker)),
        (Kind::CustomVoice, Requested::Description(_)) => Err(RequestError::UnknownVoice(
            "this model speaks with one of its own voices, not a described one".to_string(),
        )),
        (Kind::VoiceDesign, Requested::Description(d)) => {
            Ok(Conditioning::Description(d.to_string()))
        }
        // Not the configured description: a request naming no voice is one
        // whose user stored no preference, and the picker is showing them
        // the manifest's `default_voice` — which is this. Reading the
        // option here would speak in a voice the card says is not selected.
        (Kind::VoiceDesign, Requested::Default) => Ok(Conditioning::Description(
            voices::DEFAULT_DESCRIPTION.to_string(),
        )),
        // The one id whose description is not fixed: it stands for whatever
        // the backend's description option says, and for the default when
        // that is empty — so picking Custom and writing nothing is the
        // voice a user who picked nothing gets, not a prompt with no
        // instruction in it.
        (Kind::VoiceDesign, Requested::Speaker(s)) if s == voices::CUSTOM_VOICE_ID => {
            Ok(Conditioning::Description(
                configured
                    .unwrap_or(voices::DEFAULT_DESCRIPTION)
                    .to_string(),
            ))
        }
        // The twelve pre-made designs, which are ordinary declared voices:
        // the daemon has already refused anything this model does not list,
        // so an id that misses here is one the manifest and the table
        // disagree about — a build-time bug, and the test in `voices` is
        // what keeps it one.
        (Kind::VoiceDesign, Requested::Speaker(s)) => voices::design(s)
            .map(|description| Conditioning::Description(description.to_string()))
            .ok_or_else(|| {
                RequestError::UnknownVoice(format!(
                    "unknown voice {s}; this model builds a voice from a description, \
                         so its voice ids are the designs it declares or desc:<description>"
                ))
            }),
        // Registration is a separate request, and the daemon makes it
        // before the first synthesis naming the voice. An id that is not
        // here is one whose registration failed or never happened, which is
        // worth saying plainly rather than synthesizing in some other voice.
        (Kind::Base, Requested::Cloned(uuid)) => {
            if registered(uuid) {
                Ok(Conditioning::Cloned(uuid.to_string()))
            } else {
                Err(RequestError::UnknownVoice(format!(
                    "the voice {uuid} was never registered with this load"
                )))
            }
        }
        // A Base checkpoint conditioned on nothing speaks in a voice that
        // changes from one request to the next, so there is no sensible
        // default to fall back to.
        (Kind::Base, Requested::Default) => Err(RequestError::UnknownVoice(
            "this model speaks in a cloned voice, so a request has to name one".to_string(),
        )),
        (Kind::Base, Requested::Speaker(s) | Requested::Description(s)) => {
            Err(RequestError::UnknownVoice(format!(
                "unknown voice {s}; this model clones a voice from a recording, \
                     so its voice ids look like voice:<uuid>"
            )))
        }
        (Kind::CustomVoice | Kind::VoiceDesign, Requested::Cloned(_)) => {
            Err(RequestError::UnknownVoice(
                "this model cannot clone a voice from reference audio".to_string(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::sampling::Sampling;

    /// The speech of a canonical 24 kHz mono s16le WAV, as floats.
    #[cfg(any(
        feature = "cuda",
        feature = "rocm",
        feature = "metal",
        feature = "vulkan",
        feature = "wgpu"
    ))]
    fn wav_samples(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        let mut at = 12;
        while at + 8 <= bytes.len() {
            let id = &bytes[at..at + 4];
            let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
            if id == b"data" {
                return bytes[at + 8..(at + 8 + len).min(bytes.len())]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.)
                    .collect();
            }
            at += 8 + len + (len & 1);
        }
        panic!("{} holds no data chunk", path.display())
    }

    /// The captured passes give the codes the plain ones do, token for token, the talker's
    /// first codes and the code predictor's alike: each of the two captured alone, then both,
    /// against neither, on a few sentences and seeds of the real checkpoint. Run it on a GPU:
    ///
    /// ```text
    /// QWEN_TTS_TEST_BACKEND=<backend dir> QWEN_TTS_TEST_MODEL=qwen3-tts-0.6b-base \
    /// QWEN_TTS_TEST_CACHE=<kernel cache dir> \
    /// QWEN_TTS_TEST_REF=<24 kHz mono WAV> QWEN_TTS_TEST_REF_TEXT='<its transcript>' \
    /// cargo test --release -- --ignored --test-threads=1 captured_passes_match_plain_ones
    /// ```
    ///
    /// A Base checkpoint clones the voice of `QWEN_TTS_TEST_REF`; another speaks in its default
    /// voice. `QWEN_TTS_TEST_FRAMES` caps every generation, 150 frames by default.
    #[cfg(any(
        feature = "cuda",
        feature = "rocm",
        feature = "metal",
        feature = "vulkan",
        feature = "wgpu"
    ))]
    #[test]
    #[ignore = "needs a GPU and a checkpoint"]
    #[allow(
        clippy::too_many_lines,
        reason = "one end-to-end comparison, read top to bottom"
    )]
    fn captured_passes_match_plain_ones() {
        let var = |name: &str| std::env::var(name).ok();
        let (Some(backend), Some(name)) =
            (var("QWEN_TTS_TEST_BACKEND"), var("QWEN_TTS_TEST_MODEL"))
        else {
            panic!("QWEN_TTS_TEST_BACKEND and QWEN_TTS_TEST_MODEL are not set");
        };
        let _ = env_logger::builder().is_test(true).try_init();
        configure_kernel_cache(var("QWEN_TTS_TEST_CACHE").as_deref().map(Path::new));
        let frames_cap: usize = var("QWEN_TTS_TEST_FRAMES").map_or(150, |n| n.parse().unwrap());
        let started = std::time::Instant::now();
        let mut model = QwenTts::load(Path::new(&backend), &name, None, &|_| {}).unwrap();
        eprintln!("loaded {name} in {:.1?}", started.elapsed());
        let voice = if model.clones_voices() {
            let reference =
                var("QWEN_TTS_TEST_REF").expect("a Base checkpoint needs QWEN_TTS_TEST_REF");
            let samples = wav_samples(Path::new(&reference));
            let transcript = var("QWEN_TTS_TEST_REF_TEXT");
            model
                .register_voice(
                    "00000000-0000-0000-0000-000000000001",
                    transcript.as_deref(),
                    &samples,
                )
                .unwrap();
            Requested::Cloned("00000000-0000-0000-0000-000000000001")
        } else {
            Requested::Default
        };
        let sentences = [
            "Hello there, how are you doing today?",
            "The meeting has been moved to nine thirty tomorrow morning.",
            "She sells sea shells by the sea shore.",
        ];
        let seeds = [1234_u64, 42];
        let mut mismatches = Vec::new();
        for text in sentences {
            let prepared = model
                .prepare(text, voice, None, Some("en"), None, None)
                .unwrap();
            for seed in seeds {
                let generation = GenerationConfig {
                    max_new_tokens: frames_cap,
                    seed,
                    ..Default::default()
                };
                let mut runs = Vec::new();
                // Neither captured first, twice: the second is the reference the others are
                // held to. The first run of a prompt meets new shapes, and while the autotune
                // tunes one it may compute with a kernel it does not end up choosing, whose
                // rounding differs; the second runs the kernels every later run does.
                for (talker, code_predictor) in [
                    (false, false),
                    (false, false),
                    (true, false),
                    (false, true),
                    (true, true),
                ] {
                    model.talker.set_graphs(talker, code_predictor);
                    let started = std::time::Instant::now();
                    let frames = QwenTts::generate_frames(
                        &mut model.talker,
                        &model.voices,
                        &prepared,
                        &generation,
                        |_, _| Next::Go,
                    )
                    .unwrap();
                    let per_frame = started.elapsed() / u32::try_from(frames.len().max(1)).unwrap();
                    eprintln!(
                        "{text:?} seed {seed} graphs talker {talker} code predictor {code_predictor}: \
                         {} frames{}, {per_frame:.1?} a frame (hardware: talker {:?}, code \
                         predictor {:?})",
                        frames.len(),
                        if frames.len() == frames_cap {
                            " (the cap, no end of speech)"
                        } else {
                            ""
                        },
                        model.talker.talker_graph_is_hardware(),
                        model.talker.code_predictor_graph_is_hardware(),
                    );
                    runs.push(((talker, code_predictor), frames));
                }
                let (_, first_plain) = &runs[0];
                let (_, plain) = &runs[1];
                eprintln!(
                    "{text:?} seed {seed}: the first plain run {} the second",
                    if first_plain == plain {
                        "matches"
                    } else {
                        "differs from"
                    }
                );
                for ((talker, code_predictor), frames) in &runs[2..] {
                    if frames != plain {
                        let first = plain
                            .iter()
                            .zip(frames)
                            .position(|(a, b)| a != b)
                            .unwrap_or(plain.len().min(frames.len()));
                        let column = |frames: &Vec<Vec<u32>>| frames.get(first).cloned();
                        mismatches.push(format!(
                            "{text:?} seed {seed} graphs talker {talker} code predictor \
                             {code_predictor}: {} frames against {}, first differing frame \
                             {first}: {:?} against {:?}",
                            frames.len(),
                            plain.len(),
                            column(frames),
                            column(plain),
                        ));
                    }
                }
            }
        }
        model.talker.set_graphs(true, true);
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    /// A checkpoint (`QWEN_TTS_TEST_BACKEND`, `QWEN_TTS_TEST_MODEL`) says
    /// `QWEN_TTS_TEST_TEXT` in its default voice, from seed `QWEN_TTS_SEED` (1234 if unset),
    /// into the 24 kHz mono s16le WAV `QWEN_TTS_TEST_WAV`, for an ear or a speech recognizer to
    /// check: a GGUF checkpoint's mapping, say. Runs on any backend.
    #[test]
    #[ignore = "needs a checkpoint"]
    fn a_checkpoint_speaks_into_a_wav() {
        let var = |name: &str| std::env::var(name).ok();
        let (Some(backend), Some(name), Some(wav)) = (
            var("QWEN_TTS_TEST_BACKEND"),
            var("QWEN_TTS_TEST_MODEL"),
            var("QWEN_TTS_TEST_WAV"),
        ) else {
            panic!("QWEN_TTS_TEST_BACKEND, QWEN_TTS_TEST_MODEL and QWEN_TTS_TEST_WAV are not set");
        };
        let _ = env_logger::builder().is_test(true).try_init();
        let text = var("QWEN_TTS_TEST_TEXT")
            .unwrap_or_else(|| "The quick brown fox jumps over the lazy dog.".to_string());
        let seed = var("QWEN_TTS_SEED").map_or(1234, |s| s.parse().unwrap());
        let started = std::time::Instant::now();
        // The weights only: a CPU would take minutes over the warm-up, which changes nothing
        // in what a generation computes.
        let sink = |_| {};
        let tracker = Tracker::new(Phase::Loading, &sink);
        let mut model =
            QwenTts::load_weights(Path::new(&backend), &name, None, Phase::Loading, &tracker)
                .unwrap();
        eprintln!("loaded {name} in {:.1?}", started.elapsed());
        let prepared = model
            .prepare(&text, Requested::Default, None, Some("en"), None, None)
            .unwrap();
        let generation = GenerationConfig {
            max_new_tokens: 400,
            seed,
            ..Default::default()
        };
        let frames = QwenTts::generate_frames(
            &mut model.talker,
            &model.voices,
            &prepared,
            &generation,
            |_, _| Next::Go,
        )
        .unwrap();
        let codes: Vec<u32> = frames.concat();
        let pcm = model.speech_tokenizer.decode(&codes, 300, 25);
        eprintln!(
            "{} frames, {:.2} s of audio, in {:.1?}",
            frames.len(),
            f64::from(u32::try_from(pcm.len()).unwrap()) / 24_000.0,
            started.elapsed()
        );
        let mut bytes = Vec::with_capacity(44 + 2 * pcm.len());
        let data = u32::try_from(2 * pcm.len()).unwrap();
        bytes.extend(b"RIFF");
        bytes.extend((36 + data).to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(24_000u32.to_le_bytes());
        bytes.extend(48_000u32.to_le_bytes());
        bytes.extend(2u16.to_le_bytes());
        bytes.extend(16u16.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend(data.to_le_bytes());
        for sample in pcm {
            #[allow(clippy::cast_possible_truncation)]
            let sample = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            bytes.extend(sample.to_le_bytes());
        }
        std::fs::write(&wav, bytes).unwrap();
    }

    /// The talker cannot outrun the daemon's 32 MiB cap on one response: at
    /// 24 kHz mono s16le, the longest utterance it may generate must stay
    /// under it, or a runaway generation would be aborted with nothing said.
    #[test]
    fn the_generation_cap_stays_under_the_daemons_audio_cap() {
        let seconds = seconds_of(MAX_NEW_TOKENS, NOMINAL_FRAMES_PER_SECOND);
        let bytes = seconds * 24_000.0 * 2.0;
        assert!(
            bytes < 32.0 * 1024.0 * 1024.0,
            "{seconds:.0}s is {bytes:.0} bytes, past the 32 MiB cap"
        );
    }

    /// Every sound reading fits its limit, and a short text's limit is far under the cap: the
    /// longest measured ones for their texts, in frames, with the tokens of those.
    #[test]
    fn the_frame_limit_lets_long_readings_through() {
        for (tokens, frames) in [(9, 88), (12, 129), (17, 166), (137, 674), (315, 2022)] {
            let limit = frame_limit(tokens, false);
            assert!(
                frames < limit,
                "{frames} frames for {tokens} tokens reach {limit}"
            );
        }
        assert!(frame_limit(66, false) < MAX_NEW_TOKENS / 3);
        assert!(frame_limit(66, true) > frame_limit(66, false));
    }

    /// The first sound goes out at once, what follows no sooner than it is needed, and all of
    /// it before the listener comes to it.
    #[test]
    fn sound_is_sent_ahead_of_the_listener_but_not_far() {
        use std::time::Duration;
        assert!(is_due(0., None));
        assert!(is_due(4., Some(Duration::ZERO)));
        assert!(!is_due(6., Some(Duration::ZERO)));
        for heard in 0..60_u32 {
            let at = f64::from(heard) + 2.;
            let elapsed = Duration::from_secs(u64::from(heard));
            assert!(is_due(at, Some(elapsed)), "{at} s late");
        }
    }

    /// A start that is unsure is drawn again before anything is sent, a reading that loses its
    /// place from what was sent, and one that is sure throughout is left alone.
    #[test]
    fn a_reading_that_loses_its_place_is_drawn_again() {
        let sound = |frame: usize| if frame.is_multiple_of(5) { 2.4 } else { 0.6 };
        let mut watch = Watch::new(Some(400));
        for frame in 0..399 {
            assert_eq!(watch.after_frame(sound(frame)), Course::Fine, "{frame}");
        }
        assert_eq!(watch.after_frame(0.), Course::Endless);

        let mut watch = Watch::new(Some(400));
        let course = (0..STREAM_CHUNK_FRAMES)
            .map(|_| watch.after_frame(2.))
            .last();
        assert_eq!(course, Some(Course::Unsure));

        let mut watch = Watch::new(Some(400));
        for frame in 0..150 {
            assert_eq!(watch.after_frame(sound(frame)), Course::Fine);
        }
        let lost = (0..LOST_FRAMES).any(|_| watch.after_frame(2.2) == Course::Lost);
        assert!(lost, "not found after {LOST_FRAMES} frames");
        let sound = watch.sound();
        assert!((130..=150).contains(&sound), "lost from {sound}");
        assert_eq!(watch.go_back(100), Some(100));
        // What was undecided before doesn't count against the new draw.
        assert_eq!(watch.sound(), 100);
        assert_eq!(watch.after_frame(2.2), Course::Fine);
    }

    /// A warm-up's talker may be all zeros, which is as undecided as can be. It still runs as far
    /// as the warm-up asks for, or the decoder and the longer caches would stay cold.
    #[test]
    fn a_warm_up_is_not_watched() {
        let mut watch = Watch::new(None);
        for _ in 0..MAX_NEW_TOKENS {
            assert_eq!(watch.after_frame(7.6), Course::Fine);
        }
    }

    /// Of starts that are all unsure the surest is taken, whichever it was.
    #[test]
    fn the_surest_of_unsure_starts_is_taken() {
        for surest in 0..=OTHER_STARTS {
            let mut watch = Watch::new(Some(400));
            for start in 0..=OTHER_STARTS {
                let figure = if start == surest { 2. } else { 2.5 };
                let from = watch.undecided.len();
                let course = (from..STREAM_CHUNK_FRAMES)
                    .map(|_| watch.after_frame(figure))
                    .last();
                assert_eq!(course, Some(Course::Unsure));
                let codes = vec![u32::try_from(start).unwrap(); STREAM_CHUNK_FRAMES];
                let next = watch.other_start(&codes);
                if start < OTHER_STARTS {
                    assert_eq!(next, OtherStart::Draw);
                } else if surest == start {
                    assert_eq!(next, OtherStart::Keep);
                } else {
                    let first = u32::try_from(surest).unwrap();
                    assert_eq!(next, OtherStart::Take(vec![first; STREAM_CHUNK_FRAMES]));
                }
            }
            assert_eq!(watch.undecided.len(), STREAM_CHUNK_FRAMES);
            assert_eq!(watch.after_frame(1.), Course::Fine);
        }
    }

    /// A long text lost near its end keeps what is sound, but for the frames the loss began in,
    /// and more of them go with each try.
    #[test]
    fn a_long_reading_is_drawn_again_from_near_the_loss() {
        let mut watch = Watch::new(Some(3240));
        let mut lose_at = |lost: usize, sent: usize| {
            while watch.undecided.len() < lost {
                assert_eq!(watch.after_frame(0.7), Course::Fine);
            }
            while watch.after_frame(3.) != Course::Lost {}
            let from = watch.sound();
            (from, watch.go_back(sent).unwrap())
        };
        let (from, kept) = lose_at(1700, 300);
        assert!((1660..=1700).contains(&from), "lost from {from}");
        assert_eq!(kept, from - BACK_FRAMES);
        let (from, kept) = lose_at(1700, 300);
        assert_eq!(kept, from - 2 * BACK_FRAMES);
        // Never into what the listener has.
        assert_eq!(lose_at(1700, 1500).1, 1500);
    }

    /// What waits is spoken when the cap cuts a long text off, but not what a short one goes on
    /// with past its limit, nor what comes after the talker was lost.
    #[test]
    fn an_endless_reading_keeps_what_is_sound() {
        let read = |limit: usize, frames: usize, lost: usize| {
            let mut watch = Watch::new(Some(limit));
            for frame in 0..frames {
                watch.after_frame(if frame < lost { 0.7 } else { 3. });
            }
            watch.sound()
        };
        assert_eq!(read(3240, MAX_NEW_TOKENS, usize::MAX), MAX_NEW_TOKENS);
        assert_eq!(read(184, 184, usize::MAX), 92);
        assert!((960..=1000).contains(&read(3240, MAX_NEW_TOKENS, 1000)));
        assert!((30..=60).contains(&read(184, 184, 60)));
    }

    /// The tries are few, and none is spent on a reading that is mostly out.
    #[test]
    fn a_reading_is_not_drawn_again_forever() {
        let mut watch = Watch::new(Some(400));
        assert_eq!(watch.go_back(201), None);
        assert_eq!(
            (0..100).filter_map(|_| watch.go_back(50)).count(),
            SECOND_TRIES
        );
    }

    /// Speech without an end is ended in its next pause, without a click.
    #[test]
    fn an_endless_reading_ends_at_a_pause() {
        let rate = 24_000;
        // Loud, but for a pause from 0.8 to 0.9 s.
        let pcm: Vec<f32> = (0..2 * rate)
            .map(|at| {
                if (19_200..21_600).contains(&at) {
                    0.001
                } else {
                    0.5
                }
            })
            .collect();
        let ended = end_at_a_pause(&pcm, rate);
        assert!((19_200..=21_600).contains(&ended.len()), "{}", ended.len());
        assert_eq!(ended.last(), Some(&0.));
        assert_eq!(end_at_a_pause(&[0.5; 10], rate).len(), 10);
        assert_eq!(end_at_a_pause(&[], rate), [0_f32; 0]);
    }

    /// A request's own instructions win, and the default reaches only a checkpoint that
    /// follows instructions.
    #[test]
    fn a_requests_own_tone_wins() {
        assert_eq!(tone(Some("Whisper."), true), Some("Whisper."));
        assert_eq!(tone(None, true), Some(DEFAULT_TONE));
        assert_eq!(tone(None, false), None);
        assert_eq!(tone(Some("Whisper."), false), Some("Whisper."));
    }

    /// The request's own instructions, then the option, then the default. The first two are asked
    /// for, and get the longer frame limit.
    #[test]
    fn a_request_comes_before_the_speaking_style() {
        let (own, style) = (Some("Whisper."), Some("Slowly and warmly."));
        assert_eq!(asked(own, style, true), own);
        assert_eq!(asked(None, style, true), style);
        assert_eq!(asked(own, Some(DEFAULT_TONE), true), own);
        assert_eq!(asked(own, style, false), own);
        for unset in [None, Some(DEFAULT_TONE)] {
            assert_eq!(asked(None, unset, true), None);
            assert_eq!(tone(asked(None, unset, true), true), Some(DEFAULT_TONE));
        }
    }

    /// Only the 1.7B CustomVoice checkpoint reads the option: the 0.6B ones ignore instructions,
    /// a description says how its voice speaks, and a clone speaks as its recording does.
    #[test]
    fn the_other_models_ignore_the_speaking_style() {
        let style = Some("Slowly and warmly.");
        let spoken = |kind: Kind, ignores_instructions| {
            let follows = kind.takes_a_tone(ignores_instructions);
            tone(asked(None, style, follows), follows)
        };
        assert_eq!(spoken(Kind::CustomVoice, false), style);
        assert_eq!(spoken(Kind::CustomVoice, true), None);
        for kind in [Kind::VoiceDesign, Kind::Base] {
            assert_eq!(spoken(kind, false), None);
            assert_eq!(spoken(kind, true), None);
        }
    }

    /// The daemon sends the manifest's default while the user has set nothing, so it has to be
    /// the text that counts as nothing asked for. No `choices`, which would make it a dropdown.
    #[test]
    fn the_default_tone_is_what_the_manifest_declares() {
        let manifest = include_str!("../backend.toml");
        let field = |key| crate::manifest_probe::option_field(manifest, voices::STYLE_OPTION, key);
        assert_eq!(field("default"), Some(DEFAULT_TONE));
        assert_eq!(field("type"), Some("string"));
        assert_eq!(
            crate::manifest_probe::declared_choices(manifest, voices::STYLE_OPTION),
            None
        );
    }

    /// Time-to-first-sound is a chunk of audio, so the chunk has to be short
    /// enough that speech starts promptly once generation is under way.
    #[test]
    fn a_stream_chunk_is_a_couple_of_seconds() {
        let seconds = seconds_of(STREAM_CHUNK_FRAMES, NOMINAL_FRAMES_PER_SECOND);
        assert!((0.5..=3.0).contains(&seconds), "{seconds}s per chunk");
    }

    /// Every decode is padded up to one window, so no decode may outgrow it —
    /// `decode_window` asserts, and it would do so mid-utterance. The context a
    /// decoder asks for is whatever it asks for, so the invariant is checked
    /// across a range of them rather than for the one a checkpoint happens to
    /// want.
    #[test]
    fn no_decode_of_a_stream_outgrows_the_window() {
        for context_frames in [0, 1, STREAM_CHUNK_FRAMES, 73, STREAM_CONTEXT_FRAMES, 580] {
            let window = context_frames + STREAM_CHUNK_FRAMES;
            for total in 1..=4 * window {
                let mut written = 0;
                for generated in 1..=total {
                    if generated - written < STREAM_CHUNK_FRAMES {
                        continue;
                    }
                    let (_, span) = decode_span(written, generated, context_frames);
                    assert!(span <= window, "chunk of {span} frames past {window}");
                    written = generated;
                }
                if total > written {
                    let (_, span) = decode_span(written, total, context_frames);
                    assert!(span <= window, "flush of {span} frames past {window}");
                }
            }
        }
    }

    /// A decode that asks for no context at all still has to come out
    /// well-formed, since that is the first chunk of every utterance; once
    /// there is history, all of it is carried until the context is full, and
    /// exactly that much afterwards.
    #[test]
    fn a_decode_carries_the_context_it_is_given() {
        assert_eq!(
            decode_span(0, STREAM_CHUNK_FRAMES, 150),
            (0, STREAM_CHUNK_FRAMES)
        );
        assert_eq!(decode_span(25, 50, 150), (25, 50));
        assert_eq!(decode_span(150, 175, 150), (150, 175));
        assert_eq!(decode_span(175, 200, 150), (150, 175));
        assert_eq!(decode_span(400, 425, 150), (150, 175));
    }

    /// The stream carries the context the decoder asks for, up to the budget.
    /// A figure short of the decoder's own leaves every chunk past the first
    /// without most of its history, a loss that starts at the first seam and
    /// never recovers.
    #[test]
    fn the_stream_carries_the_decoders_context_up_to_the_budget() {
        assert_eq!(stream_context_frames(Some(73)), 73);
        assert_eq!(stream_context_frames(Some(150)), 150);
        assert_eq!(stream_context_frames(Some(580)), 150);
        assert_eq!(stream_context_frames(None), 150);
    }

    /// One text asked for twice is two draws, as it is from the reference; the
    /// vendored default would make it one.
    #[test]
    fn every_request_draws_its_own_seed() {
        let seeds: std::collections::HashSet<u64> = (0..16).map(|_| fresh_seed()).collect();
        assert_eq!(seeds.len(), 16);
        assert!(!seeds.contains(&GenerationConfig::default().seed));
    }

    /// The check that matters, on real weights: every chunk the stream hands
    /// out, one frame pushed at a time through [`ChunkDecoder`], against one
    /// decode of the whole utterance. Needs a checkpoint, a GPU and a file of
    /// codes, so it runs by hand:
    ///
    /// ```sh
    /// QWEN_TTS_CODEC=$HOME/.local/share/super-voice/backends/app.super-voice.qwen-tts/models/qwen3-tts-1.7b-base/speech_tokenizer \
    /// QWEN_TTS_CODES=/path/to/codes.bin \
    /// cargo test --release --no-default-features --features cuda -- --ignored --nocapture a_streamed_decode
    /// ```
    ///
    /// `codes.bin` is what the talker generates, frame-major little-endian
    /// `u32`, `num_code_groups` to a frame. What it printed is in
    /// `docs/port-notes.md`.
    #[test]
    #[ignore = "needs a checkpoint, a GPU and a file of codes; see the doc comment"]
    fn a_streamed_decode_matches_a_whole_decode() {
        let (Ok(codec_dir), Ok(codes_file)) = (
            std::env::var("QWEN_TTS_CODEC"),
            std::env::var("QWEN_TTS_CODES"),
        ) else {
            eprintln!("QWEN_TTS_CODEC and QWEN_TTS_CODES are not set; nothing to check");
            return;
        };
        let codec_dir = std::path::PathBuf::from(codec_dir);
        let cfg: SpeechTokenizerConfig =
            serde_json::from_slice(&std::fs::read(codec_dir.join("config.json")).unwrap()).unwrap();
        let device = crate::qwen3::test_device();
        let mut speech_tokenizer = SpeechTokenizer::load(
            &cfg,
            &codec_dir.join("model.safetensors"),
            &device,
            &Arc::default(),
        )
        .unwrap();
        let codes: Vec<u32> = std::fs::read(codes_file)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| u32::from_le_bytes(bytes))
            .collect();
        let groups = speech_tokenizer.num_code_groups();
        let frames = codes.len() / groups;

        let whole = speech_tokenizer.decode_chunk(&codes);
        let mut decoder = ChunkDecoder::new(&mut speech_tokenizer);
        eprintln!(
            "{frames} frames, {} of context a chunk, window of {}",
            decoder.context_frames, decoder.window_frames
        );
        let mut streamed = Vec::with_capacity(whole.len());
        let mut timings = Vec::new();
        for frame in codes.chunks_exact(groups) {
            let started = std::time::Instant::now();
            decoder.push(frame);
            if decoder.pending() == STREAM_CHUNK_FRAMES
                && let Some(pcm) = decoder.chunk()
            {
                timings.push(started.elapsed());
                streamed.extend(pcm);
            }
        }
        while let Some(pcm) = decoder.chunk() {
            streamed.extend(pcm);
        }
        assert_eq!(streamed.len(), whole.len());

        let signal: f64 = whole.iter().map(|&x| f64::from(x).powi(2)).sum();
        let noise: f64 = whole
            .iter()
            .zip(&streamed)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        let snr = 10. * (signal / noise.max(1e-300)).log10();
        // The first decode carries the shape's kernel tuning; the rest are the cost.
        let steady = &timings[1..];
        let mean =
            steady.iter().sum::<std::time::Duration>() / u32::try_from(steady.len()).unwrap();
        eprintln!(
            "streamed vs whole: {snr:.1} dB; {} chunk decodes, {:.0} ms each after the first ({:.0} ms)",
            timings.len(),
            mean.as_secs_f64() * 1e3,
            timings[0].as_secs_f64() * 1e3
        );
        assert!(
            snr >= 60.,
            "the stream is {snr:.1} dB from a whole decode; 60 is the decoder's own noise"
        );

        // What the window costs, warm, against one carrying 73 frames of
        // context.
        let mut time = |window: usize| {
            let context = window - STREAM_CHUNK_FRAMES;
            let prefix = &codes[..window * groups];
            speech_tokenizer.decode_window(prefix, context, window, STREAM_CHUNK_FRAMES);
            let started = std::time::Instant::now();
            for _ in 0..5 {
                speech_tokenizer.decode_window(prefix, context, window, STREAM_CHUNK_FRAMES);
            }
            started.elapsed() / 5
        };
        for window in [
            73 + STREAM_CHUNK_FRAMES,
            STREAM_CONTEXT_FRAMES + STREAM_CHUNK_FRAMES,
        ] {
            let took = time(window);
            eprintln!(
                "window of {window} frames: {:.0} ms a decode, warm",
                took.as_secs_f64() * 1e3
            );
        }
    }

    /// The range in this file and the `min`/`max` in the manifest are one
    /// range written twice: the daemon refuses to store anything outside the
    /// manifest's, so a value widened here alone would never arrive, and one
    /// widened there alone would be refused by [`temperature_option`] on the
    /// way in.
    #[test]
    fn the_temperature_range_is_what_the_manifest_declares() {
        let manifest = include_str!("../backend.toml");
        let field = |key| {
            crate::manifest_probe::option_field(manifest, TEMPERATURE_OPTION, key)
                .unwrap_or_else(|| panic!("the manifest declares `{key}`"))
                .parse::<f32>()
                .unwrap_or_else(|_| panic!("`{key}` is a number"))
        };
        assert_eq!(
            (field("min"), field("max")),
            TEMPERATURE_RANGE,
            "the manifest's range and this crate's disagree"
        );
        // Both ends and a grid is what makes it a slider rather than a field,
        // and a slider is not also a dropdown.
        assert!(
            crate::manifest_probe::option_field(manifest, TEMPERATURE_OPTION, "step").is_some(),
            "the option declares no step, so it renders as a text field"
        );
        assert!(
            crate::manifest_probe::declared_choices(manifest, TEMPERATURE_OPTION).is_none(),
            "an option is a dropdown or a slider, not both"
        );
    }

    /// The ends have to be in that order, and the step has to divide something:
    /// the range is what [`temperature_option`] accepts, so a reversed one
    /// would refuse every value.
    #[test]
    fn the_temperature_range_climbs() {
        let (low, high) = TEMPERATURE_RANGE;
        assert!(low < high, "{TEMPERATURE_RANGE:?} is not a range");
        let manifest = include_str!("../backend.toml");
        let step: f32 = crate::manifest_probe::option_field(manifest, TEMPERATURE_OPTION, "step")
            .expect("the manifest declares a step")
            .parse()
            .expect("the step is a number");
        assert!(step > 0.0 && step <= high - low, "unusable step {step}");
    }

    /// The setting a request arrives without is the default, so the range has to
    /// reach it — otherwise the slider cannot express
    /// "leave it alone" and every position on it is a change.
    #[test]
    fn the_default_temperature_is_inside_the_range() {
        let default = match GenerationConfig::default().sampling {
            Sampling::TopKThenTopP { temperature, .. } | Sampling::TopP { temperature, .. } => {
                temperature
            }
            Sampling::ArgMax => panic!("the checkpoints sample; they do not take the argmax"),
        };
        assert_eq!(temperature_option(Some("0.7")), Some(default));
        let (low, high) = TEMPERATURE_RANGE;
        assert!((low..=high).contains(&default), "{default} is out of range");
        // And the manifest says so too: the slider rests on its `default`, so
        // that number and the default here have to be the same or
        // the settings sheet shows a temperature the model is not using.
        let manifest = include_str!("../backend.toml");
        let declared: f32 =
            crate::manifest_probe::option_field(manifest, TEMPERATURE_OPTION, "default")
                .expect("a slider declares the value it rests on")
                .parse()
                .expect("the default is a number");
        // Both are meant to be the one number 0.7, so the tolerance is only
        // here to keep the lint quiet about comparing floats at all: what this
        // guards is the two drifting apart, not their last bit.
        assert!(
            (declared - default).abs() < f32::EPSILON,
            "the manifest's default ({declared}) and this crate's ({default}) disagree"
        );
    }

    /// An unset option leaves the default temperature in place. It is
    /// the difference between a setting and a default.
    #[test]
    fn an_unset_temperature_overrides_nothing() {
        assert_eq!(temperature_option(None), None);
        assert_eq!(temperature_option(Some("")), None);
        assert_eq!(temperature_option(Some("  ")), None);
    }

    /// Both ends inclusive, and every position the slider can stop on between
    /// them. As the daemon spells it: an option value crosses the wire as the
    /// text of an `x-voice-option-*` header, whatever its declared type.
    #[test]
    fn every_temperature_in_the_range_is_accepted() {
        let (low, high) = TEMPERATURE_RANGE;
        for spelled in [format!("{low:?}"), format!("{high:?}"), "0.85".to_string()] {
            assert!(
                temperature_option(Some(&spelled)).is_some(),
                "the manifest accepts {spelled} and this refuses it"
            );
        }
        assert_eq!(temperature_option(Some("0.6")), Some(low));
        assert_eq!(temperature_option(Some("1.2")), Some(high));
    }

    /// Out of range, not merely unusual: zero divides the logits by zero and a
    /// large one never settles on an end-of-speech token.
    #[test]
    fn a_temperature_outside_the_ladder_is_refused() {
        assert_eq!(temperature_option(Some("0")), None);
        assert_eq!(temperature_option(Some("-1")), None);
        assert_eq!(temperature_option(Some("2.5")), None);
        assert_eq!(temperature_option(Some("NaN")), None);
        assert_eq!(temperature_option(Some("hot")), None);
    }

    /// A value between two rungs is still in range, and is taken: the ladder
    /// bounds what is sensible, it does not enumerate what is representable.
    #[test]
    fn a_temperature_between_two_rungs_is_taken() {
        assert_eq!(temperature_option(Some("0.85")), Some(0.85));
    }

    /// Only the talker's. The code predictor draws the codec's residual detail
    /// and the reference implementation gives it its own knob, so one option
    /// must not quietly move two.
    #[test]
    fn a_temperature_moves_the_talker_and_not_the_code_predictor() {
        let default = GenerationConfig::default();
        let moved = default.sampling.clone().with_temperature(1.1);
        assert_eq!(
            moved,
            Sampling::TopKThenTopP {
                k: 50,
                p: 1.0,
                temperature: 1.1
            }
        );
        assert_eq!(
            default.subtalker_sampling,
            GenerationConfig::default().subtalker_sampling,
            "the code predictor keeps what the checkpoint gave it"
        );
    }

    #[test]
    fn checkpoint_families_are_recognized_by_type() {
        assert_eq!(Kind::parse("custom_voice").unwrap(), Kind::CustomVoice);
        assert_eq!(Kind::parse("voice_design").unwrap(), Kind::VoiceDesign);
        assert_eq!(Kind::parse("base").unwrap(), Kind::Base);
    }

    /// A family this backend does not serve is refused rather than guessed at.
    #[test]
    fn an_unknown_checkpoint_family_is_refused() {
        assert!(Kind::parse("something_else").is_err());
    }

    /// The accelerator reported to the daemon is the one this build was
    /// compiled for. A build whose `accel` and backend disagree would be
    /// installed for the wrong hosts.
    /// The warm-up takes prefixes of one string, so that string has to be at
    /// least as long as the longest rung of the ladder — otherwise the top
    /// rungs all warm the same shape and the lengths they were meant to cover
    /// stall on their first real request, silently.
    #[test]
    fn the_warm_up_text_reaches_every_length_it_is_cut_to() {
        let longest = WARM_UP_LENGTHS.iter().copied().max().expect("a ladder");
        assert!(
            WARM_UP_TEXT.chars().count() >= longest,
            "warm-up text is {} chars, short of the {longest} it is cut to",
            WARM_UP_TEXT.chars().count()
        );
    }

    /// The last prefix row holds the longest prompt a request makes: the
    /// longest design's description and the manifest's `max_input_chars` of
    /// the scripts that take the most tokens a character, plus the template
    /// and the codec's prefix (ten positions at the most). Past it, a request
    /// would tune its length on first use. Skips without the tokenizer, see
    /// `just test-tokenizer`.
    #[test]
    fn the_last_prefix_row_holds_the_longest_prompt_a_request_makes() {
        let path = std::env::var_os("SUPER_VOICE_TEST_TOKENIZER").map_or_else(
            || {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("target/test-backend/tokenizer.json")
            },
            std::path::PathBuf::from,
        );
        let Ok(tokenizer) = Tokenizer::from_file(&path) else {
            eprintln!(
                "skipping: no tokenizer at {} — run `just test-tokenizer`",
                path.display()
            );
            return;
        };
        let tokens = |s: &str| tokenizer.encode(s, false).expect("encodes").len();
        let max_chars = include_str!("../backend.toml")
            .lines()
            .filter_map(|l| l.trim().strip_prefix("max_input_chars = "))
            .map(|n| n.parse::<usize>().expect("a number"))
            .max()
            .expect("the manifest caps its input");
        let description = voices::DESIGNS
            .iter()
            .map(|&(_, _, description)| description)
            .chain([DEFAULT_TONE])
            .map(|instruct| tokens(&prompt::instruct_text(instruct)))
            .max()
            .expect("designs");
        let scripts = [
            "当暴风雨终于过去的时候，村民们走到港口去看船只还剩下什么。他们惊讶地发现，大部分船只都安然度过了那个夜晚，只是帆被撕破了，几支桨也断了。",
            "嵐がようやく過ぎ去ったとき、村人たちは港へ降りて、船がどれだけ残っているかを見に行きました。驚いたことに、ほとんどの船は無事に夜を越していました。",
            "폭풍이 마침내 지나가자 마을 사람들은 항구로 내려가 배가 얼마나 남았는지 보러 갔습니다. 놀랍게도 대부분의 배는 무사히 밤을 넘겼습니다.",
        ];
        let last = *WARM_UP_PREFIX_ROWS.last().expect("rows");
        for script in scripts {
            let text: String = script.chars().cycle().take(max_chars).collect();
            let longest = description + tokens(&text) + 10;
            assert!(
                longest <= last,
                "{max_chars} characters behind the longest design make {longest} positions, past {last}"
            );
        }
    }

    /// Each long text lands in the span of the prefix row it is there for,
    /// behind every design and with no description, as a speaker's prompt:
    /// the English between 128 and 256 positions, the Chinese between 256 and
    /// 512, counting the template and the codec's prefix with a language named
    /// (ten positions, eleven with a speaker). Skips without the tokenizer, see
    /// `just test-tokenizer`.
    #[test]
    fn each_long_warm_up_text_lands_in_the_row_it_is_there_for() {
        let path = std::env::var_os("SUPER_VOICE_TEST_TOKENIZER").map_or_else(
            || {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("target/test-backend/tokenizer.json")
            },
            std::path::PathBuf::from,
        );
        let Ok(tokenizer) = Tokenizer::from_file(&path) else {
            eprintln!(
                "skipping: no tokenizer at {} — run `just test-tokenizer`",
                path.display()
            );
            return;
        };
        let tokens = |s: &str| tokenizer.encode(s, false).expect("encodes").len();
        for ((language, text), row) in WARM_UP_LONG_TEXTS.into_iter().zip([256, 512]) {
            assert!(WARM_UP_PREFIX_ROWS.contains(&row));
            let descriptions = voices::DESIGNS
                .iter()
                .map(|&(id, _, description)| (id, tokens(&prompt::instruct_text(description))));
            let toned = tokens(&prompt::instruct_text(DEFAULT_TONE));
            let speakers = [("a speaker", 0), ("a speaker in the default tone", toned)];
            for (id, description) in descriptions.chain(speakers) {
                let positions = description + tokens(text) + 10;
                assert_eq!(
                    positions.next_power_of_two(),
                    row,
                    "the {language} text behind {id} is {positions} positions"
                );
            }
        }
    }

    #[test]
    fn the_reported_accelerator_matches_the_compiled_backend() {
        let (_, name) = select_device(None);
        // `flex`, the tests' CPU backend, reports "cpu".
        assert_eq!(name, BUILT_FOR);
        assert_eq!(ON_GPU, BUILT_FOR != "cpu");
    }
}

#[cfg(test)]
mod voice_resolution_tests {
    //! The voice-resolution matrix, which decides what a checkpoint is
    //! conditioned on. A wrong answer here still produces fluent speech, in
    //! the wrong voice, so every arm is pinned rather than listened to.
    use super::{Conditioning, Kind, RequestError, conditioning_for};
    use crate::voices::{self, Requested};

    fn speakers() -> Vec<String> {
        vec!["ryan".to_string(), "vivian".to_string()]
    }

    fn resolve(
        kind: Kind,
        voice: Requested<'_>,
        configured: Option<&str>,
    ) -> Result<Conditioning, RequestError> {
        conditioning_for(
            kind,
            &speakers(),
            Some("ryan"),
            &|uuid| uuid == "known",
            voice,
            configured,
        )
    }

    fn described(result: Result<Conditioning, RequestError>) -> String {
        match result {
            Ok(Conditioning::Description(d)) => d,
            other => panic!("expected a description, got {other:?}"),
        }
    }

    /// Custom is a declared voice id whose wording comes from the option, so
    /// picking it is what reaches the field.
    #[test]
    fn custom_speaks_the_configured_description() {
        let got = resolve(
            Kind::VoiceDesign,
            Requested::Speaker(voices::CUSTOM_VOICE_ID),
            Some("A hoarse pirate."),
        );
        assert_eq!(described(got), "A hoarse pirate.");
    }

    /// An empty field is not an instruction to describe nothing: Custom has to
    /// fall back to the same voice `default_voice` names, or clearing the field
    /// would leave the voice to the sampler.
    #[test]
    fn custom_with_an_empty_field_speaks_the_default() {
        let got = resolve(
            Kind::VoiceDesign,
            Requested::Speaker(voices::CUSTOM_VOICE_ID),
            None,
        );
        assert_eq!(described(got), voices::DEFAULT_DESCRIPTION);
    }

    /// A named design is its own wording, whatever is typed in the field —
    /// otherwise the option would silently override the picker again.
    #[test]
    fn a_named_design_ignores_the_configured_description() {
        let got = resolve(
            Kind::VoiceDesign,
            Requested::Speaker("deep-narrator-male"),
            Some("A hoarse pirate."),
        );
        assert_eq!(
            described(got),
            voices::design("deep-narrator-male").unwrap()
        );
    }

    /// No voice named is no preference stored, and the picker is showing the
    /// manifest's default — so the field must not speak for it.
    #[test]
    fn naming_no_voice_speaks_the_default_not_the_field() {
        let got = resolve(
            Kind::VoiceDesign,
            Requested::Default,
            Some("A hoarse pirate."),
        );
        assert_eq!(described(got), voices::DEFAULT_DESCRIPTION);
    }

    /// Free text per request still wins over everything, which is what keeps
    /// `described` in this model's `voice_kinds` meaningful.
    #[test]
    fn a_request_description_still_wins() {
        let got = resolve(
            Kind::VoiceDesign,
            Requested::Description("A weary sailor."),
            Some("A hoarse pirate."),
        );
        assert_eq!(described(got), "A weary sailor.");
    }

    #[test]
    fn a_design_model_refuses_an_id_it_does_not_declare() {
        let got = resolve(Kind::VoiceDesign, Requested::Speaker("ryan"), None);
        assert!(matches!(got, Err(RequestError::UnknownVoice(_))), "{got:?}");
    }

    /// The other two families are untouched by any of this: a CustomVoice
    /// checkpoint still conditions on its own speakers and a Base one on a
    /// clone, and neither reads the field.
    #[test]
    fn the_other_families_are_unchanged() {
        assert!(matches!(
            resolve(Kind::CustomVoice, Requested::Speaker("vivian"), Some("A hoarse pirate.")),
            Ok(Conditioning::Speaker(s)) if s == "vivian"
        ));
        assert!(matches!(
            resolve(Kind::CustomVoice, Requested::Default, None),
            Ok(Conditioning::Speaker(s)) if s == "ryan"
        ));
        assert!(matches!(
            resolve(Kind::CustomVoice, Requested::Speaker("custom"), None),
            Err(RequestError::UnknownVoice(_))
        ));
        assert!(matches!(
            resolve(Kind::Base, Requested::Cloned("known"), None),
            Ok(Conditioning::Cloned(id)) if id == "known"
        ));
        assert!(matches!(
            resolve(Kind::Base, Requested::Cloned("absent"), None),
            Err(RequestError::UnknownVoice(_))
        ));
        assert!(matches!(
            resolve(Kind::Base, Requested::Default, None),
            Err(RequestError::UnknownVoice(_))
        ));
    }
}
