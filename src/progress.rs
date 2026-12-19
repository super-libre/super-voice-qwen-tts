// SPDX-License-Identifier: GPL-3.0-only
//! What a load reports while it runs: the `phase`, `step` and `progress`
//! fields of `GET /v1/status` while `state` is `loading`. A prepare reports
//! the same while `state` is `preparing`: its kernel build is a load's
//! warm-up, measured the same way.
//!
//! The daemon fails a load whose `step` and `progress` both stand still for
//! 120 seconds once it has reported progress at all, so every step here is
//! measured by something that moves while the work does: the bytes of the
//! checkpoints read so far, then the warm-up's work — the entries `CubeCL`
//! writes to its kernel cache as it compiles and tunes, with the kernels of a
//! batch counted as each is compiled (see [`kernel_work`]), and the frames the
//! warm-up generates between them.

use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

use burn::cubecl::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

/// How often a running load samples its progress. The daemon polls the
/// status every 500 ms.
const SAMPLE_EVERY: Duration = Duration::from_millis(500);

/// The load as a whole: the title the app gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The first load of this model with this build: its kernels are compiled
    /// and tuned, which takes minutes.
    InitialSetup,
    /// Every load after that.
    Loading,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::InitialSetup => "initial_setup",
            Phase::Loading => "loading",
        }
    }
}

/// What the load is doing now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    LoadingWeights,
    /// The warm-up of an initial setup, which compiles and tunes every kernel.
    BuildingKernels,
    /// The warm-up of a later load, which finds them cached.
    WarmingUp,
}

impl Step {
    pub fn as_str(self) -> &'static str {
        match self {
            Step::LoadingWeights => "loading_weights",
            Step::BuildingKernels => "building_kernels",
            Step::WarmingUp => "warming_up",
        }
    }
}

/// One sample of a load's progress.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    pub phase: Option<Phase>,
    pub step: Option<Step>,
    /// The fraction of `step` done, below 1 until the step ends.
    pub progress: Option<f32>,
}

/// How a step's progress is measured.
#[derive(Clone)]
pub enum Measure {
    /// Bytes read of a known total. The counter is shared with whatever reads.
    Bytes { read: Arc<AtomicU64>, total: u64 },
    /// Units of warm-up work done since the step began, against how many are
    /// expected: kernel work in kernel-cache entries (see [`kernel_work`]),
    /// plus the frames counted into `frames` by whatever generates them.
    /// Holds the [`Watch`] that counts the kernel work, while the step lasts.
    WarmUp {
        start: u64,
        frames: Arc<AtomicU64>,
        expected: u64,
        _watch: Option<Arc<Watch>>,
    },
}

impl Measure {
    /// The warm-up about to run, counted from now.
    pub fn warm_up(frames: Arc<AtomicU64>, expected: u64) -> Self {
        let watch = Watch::open();
        Measure::WarmUp {
            start: kernel_work(),
            frames,
            expected,
            _watch: watch,
        }
    }

    fn fraction(&self) -> f32 {
        match self {
            Measure::Bytes { read, total } => {
                #[allow(clippy::cast_precision_loss)]
                let fraction = read.load(Ordering::Relaxed) as f64 / (*total).max(1) as f64;
                #[allow(clippy::cast_possible_truncation)]
                let fraction = fraction.min(0.999) as f32;
                fraction
            }
            Measure::WarmUp {
                start,
                frames,
                expected,
                ..
            } => {
                let entries = kernel_work().saturating_sub(*start);
                estimate(entries + frames.load(Ordering::Relaxed), *expected)
            }
        }
    }
}

/// Entries in `CubeCL`'s kernel cache: compiled kernels and tuning results,
/// both of which a first load writes as it goes. The throughput probes are
/// left out; they are written once, before any kernel.
pub fn cache_entries() -> u64 {
    burn::cubecl::environment::namespaces()
        .iter()
        .filter(|n| !n.namespace.starts_with("throughput/"))
        .map(|n| n.entry_count)
        .sum()
}

/// What a kernel build has done, in units of [`cache_entries`]: the entries
/// written, or while a batch compiles and has stored nothing yet, the kernels
/// it has compiled.
///
/// `CubeCL` compiles the kernels a batch gathers on many threads at once, and
/// stores them only once the whole batch is done, so a batch of slow kernels
/// writes no entry for minutes. On CUDA, where NVRTC and the driver's
/// assembler take seconds a kernel, one batch of 25 went past the daemon's two
/// minutes and the load was stopped. A kernel is counted as its thread
/// finishes it, while a [`Watch`] is open, which is what moves this during the
/// batch.
///
/// A batch whose slowest kernel alone outlasts the daemon still moves nothing
/// real. While kernels or tunes are in flight and nothing has moved for
/// [`CREEP_EVERY`], one unit is added, until [`CREEP_FOR`] after the last real
/// move: a batch that hangs then stands still, and the daemon fails the load.
///
/// Never goes back, so a fraction made of it keeps rising.
#[must_use]
pub fn kernel_work() -> u64 {
    let statistics = COLLECTOR.statistics();
    let compilation = statistics.compilation;
    let in_flight = WATCHES.load(Ordering::Relaxed) > 0
        && (compilation.registered_count > compilation.settled_count()
            || statistics.autotune.registered_count > statistics.autotune.settled_count());
    WORK.lock().unwrap_or_else(PoisonError::into_inner).count(
        cache_entries(),
        u64::try_from(compilation.compiled_count).unwrap_or(u64::MAX),
        in_flight,
        Instant::now(),
    )
}

/// How long nothing real moves, with kernels or tunes in flight, before
/// [`kernel_work`] adds a unit. The contract asks for a move every minute.
const CREEP_EVERY: Duration = Duration::from_secs(20);

/// How long after the last real move [`kernel_work`] goes on adding units.
/// Past it, a batch still in flight is taken for hung. The slowest healthy
/// gap measured, a single CUDA batch on a loaded host, was a few minutes.
const CREEP_FOR: Duration = Duration::from_mins(15);

/// Where a [`Watch`] counts the kernels and tunes.
static COLLECTOR: LazyLock<StatisticsCollector> = LazyLock::new(StatisticsCollector::new);

/// How many [`Watch`]es are open: only then is anything in flight counted.
static WATCHES: AtomicUsize = AtomicUsize::new(0);

/// What [`kernel_work`] has seen and reported.
static WORK: Mutex<Work> = Mutex::new(Work::new());

/// Counts what the process compiles and tunes into [`COLLECTOR`] while it
/// lives: an override of `CubeCL`'s `Execute` process mode, under which every
/// launch runs as it does with none open, and is counted. A measure that reads
/// [`kernel_work`] holds one, so it closes as its step ends.
///
/// Overrides of one mode and one collector join, so a prepare's kernel build
/// and a load that overlap share it. One of another mode or collector open
/// meanwhile refuses it; the step is then measured by its entries alone.
#[derive(Debug)]
pub struct Watch {
    _mode: ProcessModeOverride,
}

impl Watch {
    /// Start counting, or `None` where another override refuses it.
    #[must_use]
    pub fn open() -> Option<Arc<Self>> {
        let opened = std::panic::catch_unwind(AssertUnwindSafe(|| {
            ProcessModeOverride::new(ProcessMode::Execute, &COLLECTOR)
        }));
        if let Ok(mode) = opened {
            WATCHES.fetch_add(1, Ordering::Relaxed);
            Some(Arc::new(Self { _mode: mode }))
        } else {
            log::warn!("another CubeCL process mode is open: kernels are counted as stored");
            None
        }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        WATCHES.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The state behind [`kernel_work`].
#[derive(Debug)]
struct Work {
    /// The entries and the kernels compiled when the entries last caught up
    /// with the kernels: a batch compiles first and stores after, so the two
    /// take turns moving, and counting the further of the two since then
    /// moves with whichever does and never goes back.
    base: Option<(u64, u64)>,
    /// The real count last seen, when it last moved, and when a unit was
    /// last added.
    real: u64,
    moved_at: Option<Instant>,
    nudged_at: Option<Instant>,
    /// The units added.
    creep: u64,
    /// The most reported, should the entries ever shrink.
    shown: u64,
}

impl Work {
    const fn new() -> Self {
        Self {
            base: None,
            real: 0,
            moved_at: None,
            nudged_at: None,
            creep: 0,
            shown: 0,
        }
    }

    /// Take a reading of `entries` and of the kernels `compiled` so far, with
    /// work `in_flight` or not, at `now`; answer the count to report.
    fn count(&mut self, entries: u64, compiled: u64, in_flight: bool, now: Instant) -> u64 {
        let (entries_then, compiled_then) = *self.base.get_or_insert((entries, compiled));
        let written = entries.saturating_sub(entries_then);
        let compiled_since = compiled.saturating_sub(compiled_then);
        let real = entries_then + written.max(compiled_since);
        if written >= compiled_since {
            self.base = Some((entries, compiled));
        }
        match (self.moved_at, self.nudged_at) {
            (Some(moved_at), Some(nudged_at)) if real == self.real => {
                if in_flight
                    && now.duration_since(moved_at) < CREEP_FOR
                    && now.duration_since(nudged_at) >= CREEP_EVERY
                {
                    self.creep += 1;
                    self.nudged_at = Some(now);
                }
            }
            _ => {
                self.real = real;
                self.moved_at = Some(now);
                self.nudged_at = Some(now);
            }
        }
        self.shown = self.shown.max(real + self.creep);
        self.shown
    }
}

/// `done` of about `expected`, as a fraction that stays below 1 and keeps
/// moving however far the estimate is off.
///
/// Linear up to 90% of `expected`; from there it closes on 1 without reaching
/// it, reading 95% at `expected` itself. A card that does more work than
/// estimated slows the bar near its end rather than pinning it, which the
/// daemon would take for a stall.
fn estimate(done: u64, expected: u64) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let (done, expected) = (done as f64, expected.max(1) as f64);
    let knee = 0.9 * expected;
    let fraction = if done <= knee {
        done / expected
    } else {
        let tail = 0.1 * expected;
        1.0 - 0.1 * tail / (done - knee + tail)
    };
    #[allow(clippy::cast_possible_truncation)]
    let fraction = fraction as f32;
    fraction
}

/// Samples a load's progress into `sink` every [`SAMPLE_EVERY`] until
/// [`Tracker::finish`].
pub struct Tracker<'a> {
    sink: &'a (dyn Fn(Report) + Sync),
    phase: Phase,
    current: Mutex<Option<(Step, Measure)>>,
    done: Mutex<bool>,
    finished: Condvar,
}

impl<'a> Tracker<'a> {
    pub fn new(phase: Phase, sink: &'a (dyn Fn(Report) + Sync)) -> Self {
        sink(Report {
            phase: Some(phase),
            ..Report::default()
        });
        Self {
            sink,
            phase,
            current: Mutex::new(None),
            done: Mutex::new(false),
            finished: Condvar::new(),
        }
    }

    /// Begin `step`, reporting it at once.
    pub fn enter(&self, step: Step, measure: Measure) {
        *self.current.lock().unwrap_or_else(PoisonError::into_inner) = Some((step, measure));
        self.sample();
    }

    fn sample(&self) {
        let current = self
            .current
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let (step, progress) = match current {
            Some((step, measure)) => (Some(step), Some(measure.fraction())),
            None => (None, None),
        };
        (self.sink)(Report {
            phase: Some(self.phase),
            step,
            progress,
        });
    }

    /// Sample until [`Self::finish`]. Run on a thread of its own, beside the
    /// load it watches.
    pub fn run(&self) {
        let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        while !*done {
            (done, _) = self
                .finished
                .wait_timeout(done, SAMPLE_EVERY)
                .unwrap_or_else(PoisonError::into_inner);
            if !*done {
                self.sample();
            }
        }
    }

    /// Stop [`Self::run`], at once rather than at its next sample.
    pub fn finish(&self) {
        *self.done.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.finished.notify_all();
    }
}

/// Stops a [`Tracker`] when dropped, a panic included.
pub struct Finish<'a, 'b>(pub &'a Tracker<'b>);

impl Drop for Finish<'_, '_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A batch compiles its kernels before it stores any: the count moves
    /// with each kernel compiled, holds while their entries land, and moves
    /// on with the entries past them, never going back.
    #[test]
    fn kernel_work_moves_through_a_batch_and_never_back() {
        let t = Instant::now();
        let mut work = Work::new();
        assert_eq!(work.count(100, 0, false, t), 100);
        // Compiling: no entry yet.
        assert_eq!(work.count(100, 10, true, t), 110);
        assert_eq!(work.count(100, 25, true, t), 125);
        // Storing: the entries catch up.
        assert_eq!(work.count(110, 25, true, t), 125);
        assert_eq!(work.count(125, 25, false, t), 125);
        // Past them: two entries a kernel, and a tune.
        assert_eq!(work.count(151, 25, false, t), 151);
        // The next batch counts from there.
        assert_eq!(work.count(151, 30, true, t), 156);
    }

    /// Nothing real moves while work is in flight: a unit every
    /// `CREEP_EVERY`, until `CREEP_FOR` after the last real move.
    #[test]
    fn kernel_work_creeps_while_in_flight_and_only_for_so_long() {
        let t = Instant::now();
        let mut work = Work::new();
        assert_eq!(work.count(10, 0, true, t), 10);
        assert_eq!(work.count(10, 0, true, t + CREEP_EVERY / 2), 10);
        assert_eq!(work.count(10, 0, true, t + CREEP_EVERY), 11);
        // Nothing in flight: no creep.
        assert_eq!(work.count(10, 0, false, t + CREEP_EVERY * 3), 11);
        let mut last = 11;
        let mut at = t + CREEP_EVERY * 3;
        while at < t + CREEP_FOR + CREEP_EVERY * 5 {
            at += CREEP_EVERY;
            let counted = work.count(10, 0, true, at);
            assert!(counted >= last);
            last = counted;
        }
        // It stopped at `CREEP_FOR`: a hang stands still.
        let stopped = work.count(10, 0, true, at + CREEP_EVERY * 10);
        assert_eq!(stopped, last);
        assert!(last < 11 + (CREEP_FOR.as_secs() / CREEP_EVERY.as_secs()) + 1);
        // A real move shows at once, the units kept.
        assert_eq!(work.count(11, 0, true, at + CREEP_EVERY * 11), last + 1);
    }

    /// The watch opens on a backend with no device in use, and joins
    /// another open at once.
    #[test]
    fn watches_open_and_join() {
        let first = Watch::open();
        let second = Watch::open();
        assert!(first.is_some() && second.is_some());
        let _ = kernel_work();
    }

    #[test]
    fn the_estimate_is_linear_then_closes_on_one() {
        assert!(estimate(0, 100).abs() < f32::EPSILON);
        assert!((estimate(45, 100) - 0.45).abs() < 1e-6);
        assert!((estimate(90, 100) - 0.9).abs() < 1e-6);
        assert!((estimate(100, 100) - 0.95).abs() < 1e-6);
        let mut last = 0.0;
        // Out to ten times the estimate, where each unit still moves the
        // fraction by more than an f32 can resolve.
        for done in 0..1_000 {
            let fraction = estimate(done, 100);
            assert!(
                fraction > last || done == 0,
                "{done}: {fraction} after {last}"
            );
            assert!(fraction < 1.0, "{done}: {fraction}");
            last = fraction;
        }
    }

    #[test]
    fn bytes_stop_short_of_the_end_until_the_step_does() {
        let read = Arc::new(AtomicU64::new(50));
        let measure = Measure::Bytes {
            read: Arc::clone(&read),
            total: 100,
        };
        assert!((measure.fraction() - 0.5).abs() < 1e-6);
        read.store(100, Ordering::Relaxed);
        assert!(measure.fraction() < 1.0);
    }

    /// A warm-up that writes nothing to the kernel cache, as a warm load's
    /// does, still moves, on the frames alone.
    #[test]
    fn a_warm_up_moves_with_its_frames() {
        let frames = Arc::new(AtomicU64::new(0));
        let measure = Measure::warm_up(Arc::clone(&frames), 100);
        let before = measure.fraction();
        frames.store(30, Ordering::Relaxed);
        assert!(measure.fraction() > before);
    }

    #[test]
    fn a_tracker_reports_each_step_as_it_begins() {
        let reports = Mutex::new(Vec::new());
        let sink = |r: Report| reports.lock().unwrap().push(r);
        let tracker = Tracker::new(Phase::InitialSetup, &sink);
        let read = Arc::new(AtomicU64::new(25));
        tracker.enter(
            Step::LoadingWeights,
            Measure::Bytes {
                read: Arc::clone(&read),
                total: 100,
            },
        );
        std::thread::scope(|scope| {
            scope.spawn(|| tracker.run());
            read.store(75, Ordering::Relaxed);
            std::thread::sleep(SAMPLE_EVERY * 2);
            tracker.finish();
        });
        let reports = reports.into_inner().unwrap();
        assert_eq!(reports[0].phase, Some(Phase::InitialSetup));
        assert_eq!(reports[0].step, None);
        assert_eq!(reports[1].step, Some(Step::LoadingWeights));
        assert_eq!(reports[1].progress, Some(0.25));
        assert_eq!(reports.last().unwrap().progress, Some(0.75));
    }
}
