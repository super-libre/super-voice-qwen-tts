// SPDX-License-Identifier: GPL-3.0-only
//! The `/v1` contract, served over the Unix socket the daemon hands us.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use axum::Json;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, HeaderName, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::frames;
use crate::model::{Outcome, Prepared, QwenTts, RequestError};
use crate::model_thread::ModelThread;
use crate::progress::{Phase, Report};
use crate::voices::{self, Requested};

/// Where the model is in its lifecycle, as `GET /v1/status` reports it.
#[derive(Debug, Clone)]
enum LoadState {
    /// Serving, but no model has been asked for yet.
    Starting,
    /// A `POST /v1/prepare` is building the kernels, and has got as far as this.
    Preparing(Report),
    /// The kernels a load needs are built; no model is loaded yet.
    Prepared,
    /// A `POST /v1/load` is in flight, and has got as far as this.
    Loading(Report),
    /// Ready to synthesize.
    Ready { model: String, device: String },
    /// The load failed; the reason reaches the user through the daemon.
    Failed { reason: String },
}

/// Everything the handlers share.
pub struct AppState {
    backend_dir: PathBuf,
    /// The model, which lives on a thread of its own because it is not `Send`.
    /// Every use of it is a job sent there, and jobs run one at a time — the
    /// serialization a mutex would provide.
    model: ModelThread,
    state: RwLock<LoadState>,
    /// Set by `POST /v1/cancel`, cleared at the start of each synthesis.
    cancelled: AtomicBool,
}

impl AppState {
    /// State for a backend rooted at `backend_dir`.
    #[must_use]
    pub fn new(backend_dir: PathBuf) -> Self {
        Self {
            backend_dir,
            model: ModelThread::spawn(),
            state: RwLock::new(LoadState::Starting),
            cancelled: AtomicBool::new(false),
        }
    }

    fn set_state(&self, next: LoadState) {
        // A poisoned lock means a handler panicked mid-update. The state is a
        // plain enum with no invariant to repair, so recovering is correct and
        // keeps one panic from taking the backend down with it.
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        *guard = next;
    }

    /// Record how far a prepare or a load has got, unless it is over: a sample
    /// the sampler took just before it ended must not turn the state back.
    fn report(&self, report: Report) {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if let LoadState::Preparing(current) | LoadState::Loading(current) = &mut *guard {
            *current = report;
        }
    }

    /// End a prepare: `prepared` if it `built` the kernels, back to `starting`
    /// if not. A load sent meanwhile owns the state by now, and keeps it.
    fn end_prepare(&self, built: bool) {
        let mut guard = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if matches!(*guard, LoadState::Preparing(_)) {
            *guard = if built {
                LoadState::Prepared
            } else {
                LoadState::Starting
            };
        }
    }

    fn state(&self) -> LoadState {
        self.state
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// Build the router.
pub fn router(state: Arc<AppState>) -> axum::Router {
    axum::Router::new()
        .route("/v1/ping", get(ping))
        .route("/v1/status", get(status))
        .route("/v1/prepare", post(prepare))
        .route("/v1/load", post(load))
        .route("/v1/synthesize", post(synthesize))
        .route("/v1/cancel", post(cancel))
        .route(
            "/v1/voices",
            post(register_voice).layer(DefaultBodyLimit::max(VOICE_BODY_LIMIT)),
        )
        .route("/v1/voices/{voice}", delete(forget_voice))
        .layer(DefaultBodyLimit::max(1 << 20))
        .with_state(state)
}

async fn ping() -> Json<Value> {
    Json(json!({ "status": "success", "message": "pong" }))
}

async fn status(State(s): State<Arc<AppState>>) -> Json<Value> {
    Json(match s.state() {
        LoadState::Starting => json!({ "status": "success", "state": "starting" }),
        LoadState::Preparing(report) => with_progress("preparing", report),
        LoadState::Prepared => json!({ "status": "success", "state": "prepared" }),
        LoadState::Loading(report) => with_progress("loading", report),
        LoadState::Ready { model, device } => json!({
            "status": "success",
            "state": "ready",
            "device": device,
            "model": { "name": model },
        }),
        LoadState::Failed { reason } => json!({
            "status": "error",
            "state": "error",
            "reason": reason,
        }),
    })
}

/// The status of a prepare or a load in `state`, with how far it has got.
fn with_progress(state: &str, report: Report) -> Value {
    let mut out = json!({ "status": "success", "state": state });
    if let Some(phase) = report.phase {
        out["phase"] = json!(phase.as_str());
    }
    if let Some(step) = report.step {
        out["step"] = json!(step.as_str());
    }
    if let Some(progress) = report.progress {
        out["progress"] = json!(progress);
    }
    out
}

/// The models `backend.toml` declares: the only names a load or a prepare
/// accepts, since a name goes on to be a path under `models/`.
const MODELS: [&str; 5] = [
    "qwen3-tts-0.6b-custom-voice",
    "qwen3-tts-1.7b-custom-voice",
    "qwen3-tts-1.7b-voice-design",
    "qwen3-tts-0.6b-base",
    "qwen3-tts-1.7b-base",
];

/// The model a load or a prepare body names, if it is one this backend
/// declares, or why not: the detail of the contract's `invalid_model`.
fn declared_model(name: Option<String>) -> Result<String, String> {
    let Some(name) = name.filter(|n| !n.trim().is_empty()) else {
        return Err("no model name".to_string());
    };
    if !MODELS.contains(&name.as_str()) {
        return Err(format!("{name:?} is not a model this backend declares"));
    }
    Ok(name)
}

/// `POST /v1/load` and `POST /v1/prepare` body. `provider` is accepted and ignored — it is a
/// compatibility echo from an older identity scheme, and the contract says a
/// new backend should not validate it.
#[derive(Debug, Deserialize)]
struct LoadRequest {
    /// Optional at this layer only so a body missing it is answered with the
    /// contract's own `invalid_model` rather than axum's bare `422`.
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    device: Option<String>,
}

/// `POST /v1/prepare` — build the kernels a load of the model will need from
/// its small files alone, while the daemon is still fetching its weights.
///
/// Answers `202` at once, as a load does, and reports through
/// `GET /v1/status`: `preparing`, then `prepared`. It never fails a load: a
/// prepare that errors or panics is logged and goes back to `starting`, and
/// the load then builds the kernels itself. The build is a job on the model
/// thread, so a load sent meanwhile is queued behind it and starts once the
/// build has handed its memory back.
async fn prepare(State(s): State<Arc<AppState>>, body: Option<Json<LoadRequest>>) -> Response {
    let Some(Json(req)) = body else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_model",
            "malformed prepare body",
        );
    };
    let name = match declared_model(req.name) {
        Ok(name) => name,
        Err(detail) => return json_error(StatusCode::BAD_REQUEST, "invalid_model", &detail),
    };
    let accepted = || {
        (
            StatusCode::ACCEPTED,
            Json(json!({ "status": "success", "message": "Preparing started" })),
        )
            .into_response()
    };

    {
        let mut guard = s.state.write().unwrap_or_else(PoisonError::into_inner);
        match &*guard {
            LoadState::Loading(_) | LoadState::Ready { .. } => {
                return json_error(
                    StatusCode::CONFLICT,
                    "already_loading",
                    "a load has already begun",
                );
            }
            LoadState::Preparing(_) | LoadState::Prepared => return accepted(),
            LoadState::Starting | LoadState::Failed { .. } => {}
        }
        if QwenTts::kernels_built(&name) {
            *guard = LoadState::Prepared;
            return accepted();
        }
        *guard = LoadState::Preparing(Report::default());
    }

    let state = Arc::clone(&s);
    let device = req.device;
    let queued = s.model.submit(move |_| {
        let report = |report: Report| state.report(report);
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            QwenTts::build_kernels(&state.backend_dir, &name, device.as_deref(), &report)
        }))
        .unwrap_or_else(|panic| {
            Err(anyhow::anyhow!(
                "the build panicked: {}",
                panic_message(&*panic)
            ))
        });
        match &built {
            Ok(()) => log::info!("built the kernels of {name}; prepared"),
            Err(e) => log::warn!("building the kernels ahead of the load failed: {e:#}"),
        }
        state.end_prepare(built.is_ok());
    });
    if !queued {
        s.end_prepare(false);
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference_failed",
            "the model thread is gone",
        );
    }
    accepted()
}

/// `POST /v1/load` — answer `202` immediately and load in the background.
///
/// The daemon polls `GET /v1/status` for readiness, so returning before the
/// model is resident is the contract rather than a shortcut: mapping several
/// gigabytes of weights takes long enough to time out an HTTP request.
async fn load(State(s): State<Arc<AppState>>, body: Option<Json<LoadRequest>>) -> Response {
    let Some(Json(req)) = body else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_model",
            "malformed load body",
        );
    };
    let name = match declared_model(req.name) {
        Ok(name) => name,
        Err(detail) => return json_error(StatusCode::BAD_REQUEST, "invalid_model", &detail),
    };

    // A load in flight is refused rather than queued behind it, as the
    // contract says. A prepare still building is not a load: it goes on
    // reporting its progress, as this load's, and the whole load then counts
    // as the initial setup it is. It runs ahead of this load on the model
    // thread, so the load waits for it there.
    let preparing = {
        let mut guard = s.state.write().unwrap_or_else(PoisonError::into_inner);
        let (preparing, report) = match &*guard {
            LoadState::Loading(_) => {
                return json_error(
                    StatusCode::CONFLICT,
                    "already_loading",
                    "a load is already in progress",
                );
            }
            LoadState::Preparing(report) => (true, *report),
            _ => (false, Report::default()),
        };
        *guard = LoadState::Loading(report);
        preparing
    };
    let state = Arc::clone(&s);
    let device = req.device.clone();

    let queued = s.model.submit(move |slot| {
        // The old model goes first, so the two are never resident together.
        *slot = None;
        let report = |mut report: Report| {
            if preparing {
                // Until the load's first step, the prepare's last one stands,
                // rather than a blank step in between.
                if report.step.is_none() {
                    return;
                }
                report.phase = Some(Phase::InitialSetup);
            }
            state.report(report);
        };
        // Caught here as well as by the model thread, because only here can a
        // panic still be reported as the failed load it is: left to the
        // thread, the state would stay `loading` and the daemon would wait out
        // its timeout for a load that ended long before.
        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            QwenTts::load(&state.backend_dir, &name, device.as_deref(), &report)
        }))
        .unwrap_or_else(|panic| {
            Err(anyhow::anyhow!(
                "the load panicked: {}",
                panic_message(&*panic)
            ))
        });
        match loaded {
            Ok(model) => {
                let device = model.device_name().to_string();
                *slot = Some(model);
                state.set_state(LoadState::Ready {
                    model: name,
                    device,
                });
            }
            Err(e) => {
                log::error!("load failed: {e:#}");
                state.set_state(LoadState::Failed {
                    reason: format!("{e:#}"),
                });
            }
        }
    });
    if !queued {
        s.set_state(LoadState::Failed {
            reason: "the model thread is gone".to_string(),
        });
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference_failed",
            "the model thread is gone",
        );
    }

    (
        StatusCode::ACCEPTED,
        Json(json!({ "status": "success", "message": "Loading started" })),
    )
        .into_response()
}

/// What a panic said, when it said it with a string, as `panic!` does.
fn panic_message(panic: &(dyn std::any::Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message")
}

async fn cancel(State(s): State<Arc<AppState>>) -> Json<Value> {
    s.cancelled.store(true, Ordering::SeqCst);
    Json(json!({ "status": "success", "message": "Cancelled" }))
}

/// Body limit for `POST /v1/voices`.
///
/// Sized to the largest body the daemon can ever send, not to this manifest's
/// budget: a limit sized to the budget breaks on the next edit that raises it,
/// as a bare `413` with nothing in it to read.
///
/// The envelope: the daemon stores at most `MAX_CLIP_SECONDS` — 120 seconds —
/// and delivers 24 kHz mono `s16le`, which is 5.76 MB raw and 7.32 MiB once
/// base64 has added its third, plus a transcript it caps at 4000 characters.
/// Eight mebibytes holds all of it, so no `clone_ref_seconds` a manifest can
/// declare will be refused by a byte count. The daemon's own `MAX_UPLOAD_BYTES`
/// is reasoned the same way: set above the real ceiling, so the check that
/// reports what is actually wrong is the one that fires.
const VOICE_BODY_LIMIT: usize = 8 << 20;

/// `POST /v1/voices` body.
#[derive(Debug, Deserialize)]
struct RegisterVoiceRequest {
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    transcript: Option<String>,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    channels: Option<u32>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    audio: Option<String>,
}

/// `POST /v1/voices` — derive a cloned voice from its reference recording.
///
/// Called once per voice per load, so everything expensive happens here rather
/// than on the synthesis path.
async fn register_voice(
    State(s): State<Arc<AppState>>,
    body: Option<Json<RegisterVoiceRequest>>,
) -> Response {
    let Some(Json(req)) = body else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "unknown_voice",
            "malformed voices body",
        );
    };
    let Requested::Cloned(uuid) = voices::parse(req.voice.as_deref()) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "unknown_voice",
            "voice is missing or is not a voice:<uuid> id",
        );
    };
    let uuid = uuid.to_string();
    // The daemon downmixes, resamples and trims before it gets here, so these
    // are assertions about a contract rather than a conversion layer: a backend
    // that quietly reinterpreted mismatched audio would clone the wrong voice.
    if req.channels != Some(1) {
        return json_error(
            StatusCode::BAD_REQUEST,
            "unknown_voice",
            "a reference recording has to be mono",
        );
    }
    if req.format.as_deref() != Some("s16le") {
        return json_error(
            StatusCode::BAD_REQUEST,
            "unknown_voice",
            "a reference recording has to be s16le",
        );
    }
    let Some(audio) = req.audio else {
        return json_error(StatusCode::BAD_REQUEST, "unknown_voice", "audio is missing");
    };
    let samples = match decode_reference(&audio) {
        Ok(samples) => samples,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "unknown_voice", &e),
    };
    if !matches!(s.state(), LoadState::Ready { .. }) {
        return json_error(StatusCode::CONFLICT, "not_ready", "no model is loaded");
    }

    let transcript = req.transcript;
    let rate = req.sample_rate;
    let registered = s
        .model
        .run(move |slot| {
            let Some(model) = slot.as_mut() else {
                return Err((
                    StatusCode::CONFLICT,
                    "not_ready",
                    "no model is loaded".to_string(),
                ));
            };
            if !model.clones_voices() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "unknown_voice",
                    "this model does not clone voices".to_string(),
                ));
            }
            let expected = model.reference_sample_rate();
            if rate != Some(expected) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "unknown_voice",
                    format!("a reference recording has to be sampled at {expected} Hz"),
                ));
            }
            model
                .register_voice(&uuid, transcript.as_deref(), &samples)
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "inference_failed",
                        format!("{e:#}"),
                    )
                })
        })
        .await;

    match registered {
        Some(Ok(())) => Json(json!({ "status": "success" })).into_response(),
        Some(Err((status, code, message))) => json_error(status, code, &message),
        None => {
            log::error!("the model thread did not answer");
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference_failed",
                "registering the voice failed",
            )
        }
    }
}

/// `DELETE /v1/voices/{voice}` — release a registered cloned voice.
///
/// A voice that was never registered is already released, so this answers 200
/// either way: the daemon's goal is that the backend not be holding it.
async fn forget_voice(State(s): State<Arc<AppState>>, Path(voice): Path<String>) -> Response {
    let Requested::Cloned(uuid) = voices::parse(Some(&voice)) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "unknown_voice",
            "not a voice:<uuid> id",
        );
    };
    let uuid = uuid.to_string();
    let held = s
        .model
        .run(move |slot| slot.as_mut().is_some_and(|m| m.forget_voice(&uuid)))
        .await;
    if held == Some(true) {
        log::info!("released the voice {voice}");
    }
    Json(json!({ "status": "success" })).into_response()
}

/// Decode a base64 `s16le` reference clip into the samples the model reads.
fn decode_reference(audio: &str) -> Result<Vec<f32>, String> {
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(audio)
        .map_err(|e| format!("the reference recording is not valid base64: {e}"))?;
    if bytes.is_empty() {
        return Err("the reference recording is empty".to_string());
    }
    if bytes.len() % 2 != 0 {
        return Err("the reference recording is not a whole number of s16le samples".to_string());
    }
    let (samples, _) = bytes.as_chunks::<2>();
    Ok(samples
        .iter()
        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
        .collect())
}

/// The headers the daemon injects the description option under, in the order
/// they are read.
///
/// `x-voice-option-<name>` is the contract's spelling, with the name
/// [`voices::DESCRIPTION_OPTION`] declares. `x-tts-option-<name>` is the one
/// daemons sent before the `x-voice-*` names, and still send beside them, so a
/// daemon of either age is read. The test below is what keeps these strings
/// and that name the same pair. Written out rather than joined at runtime
/// because they are read once per request and a `HeaderMap` lookup wants a
/// `&str` it does not have to own.
const DESCRIPTION_HEADERS: [&str; 2] = [
    "x-voice-option-voice_design_description",
    "x-tts-option-voice_design_description",
];

/// The description behind [`voices::CUSTOM_VOICE_ID`], read off one request.
///
/// Read per request rather than remembered from the load. The daemon reloads
/// the model when an option changes, so remembering would usually work — but
/// the header is what the contract says is authoritative, and a setting that
/// only takes effect after several gigabytes are mapped again is a setting the
/// user will think is broken.
///
/// A header that is not UTF-8 is read as unset. The daemon stores option values
/// as text, so there is nothing a backend could recover from bytes that are not
/// — and refusing the synthesis over it would take the voice away rather than
/// fall back to it.
/// The header the daemon injects this backend's sampling option under.
///
/// The same spellings of one contract as [`DESCRIPTION_HEADERS`], held
/// together by the test below.
const TEMPERATURE_HEADERS: [&str; 2] = ["x-voice-option-temperature", "x-tts-option-temperature"];

/// The headers the daemon injects the speaking style under, as
/// [`DESCRIPTION_HEADERS`].
const STYLE_HEADERS: [&str; 2] = [
    "x-voice-option-speaking_style",
    "x-tts-option-speaking_style",
];

/// The value of the first of `names` a request carries as text.
///
/// The daemon sends an option as the UTF-8 the user typed, unescaped, so this
/// does not go through `HeaderValue::to_str`, which refuses all but ASCII.
fn first_header<'a>(headers: &'a HeaderMap, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|name| {
        headers
            .get(*name)
            .and_then(|v| std::str::from_utf8(v.as_bytes()).ok())
    })
}

/// The sampling temperature one request asks for, read off its headers.
///
/// Read per request rather than remembered from the load, and for the same
/// reason as [`configured_voice`]: the header is what the contract says is
/// authoritative, and a setting that only takes effect after several gigabytes
/// are mapped again is a setting the user will think is broken. Nothing about
/// this one needs a reload — it reaches the sampler and nothing else.
fn configured_temperature(headers: &HeaderMap) -> Option<f32> {
    let value = first_header(headers, &TEMPERATURE_HEADERS);
    crate::model::temperature_option(value)
}

fn configured_voice(headers: &HeaderMap) -> Option<String> {
    let value = first_header(headers, &DESCRIPTION_HEADERS);
    voices::configured(value).map(str::to_string)
}

/// How the option says a speaker's voice should sound, read off one request
/// for the same reason as [`configured_voice`]. It is the default's text while
/// the user has set nothing: the daemon sends an option's default too.
fn configured_style(headers: &HeaderMap) -> Option<String> {
    let value = first_header(headers, &STYLE_HEADERS);
    voices::configured(value).map(str::to_string)
}

/// `POST /v1/synthesize` body.
#[derive(Debug, Deserialize)]
struct SynthesizeRequest {
    /// Optional at this layer only so a body missing it is answered with the
    /// contract's own `invalid_text` rather than axum's bare `422`.
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
}

/// `POST /v1/synthesize` — stream framed audio as the talker generates it.
async fn synthesize(
    State(s): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Option<Json<SynthesizeRequest>>,
) -> Response {
    let Some(Json(req)) = body else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_text",
            "malformed synthesize body",
        );
    };
    let Some(text) = req.text.filter(|t| !t.trim().is_empty()) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_text",
            "text is missing or empty",
        );
    };
    if !matches!(s.state(), LoadState::Ready { .. }) {
        return json_error(StatusCode::CONFLICT, "not_ready", "no model is loaded");
    }
    // Resolved here, where the headers are, rather than on the model thread:
    // the job sent there outlives this request's borrow of them.
    let description = configured_voice(&headers);
    let style = configured_style(&headers);
    let temperature = configured_temperature(&headers);

    // Validate and tokenize before the status line is sent. Once the response
    // is a 200 the only way to report a bad voice is an error frame, which the
    // daemon surfaces as a synthesis failure rather than a bad request.
    let prepared = s
        .model
        .run(move |slot| {
            let model = slot.as_ref().ok_or(None::<RequestError>)?;
            let sample_rate = model.sample_rate();
            model
                .prepare(
                    &text,
                    voices::parse(req.voice.as_deref()),
                    Some(voices::Configured {
                        description: description.as_deref(),
                        style: style.as_deref(),
                    }),
                    req.language.as_deref(),
                    req.instructions.as_deref(),
                    temperature,
                )
                .map(|p| (p, sample_rate))
                .map_err(Some)
        })
        .await;

    let (prepared, sample_rate) = match prepared {
        Some(Ok(ready)) => ready,
        Some(Err(None)) => {
            return json_error(StatusCode::CONFLICT, "not_ready", "no model is loaded");
        }
        Some(Err(Some(e))) => return request_error(&e),
        None => {
            log::error!("the model thread did not answer");
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference_failed",
                "preparing the request failed",
            );
        }
    };

    s.cancelled.store(false, Ordering::SeqCst);

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(4);
    let state = Arc::clone(&s);
    if !s
        .model
        .submit(move |slot| stream_synthesis(slot.as_mut(), &state, &prepared, sample_rate, &tx))
    {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference_failed",
            "the model thread is gone",
        );
    }

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/vnd.super-voice.frames")
        // Under the `x-voice-*` names, and under the `x-tts-*` ones the
        // daemons before them read.
        .header(HeaderName::from_static("x-voice-sample-rate"), sample_rate)
        .header(HeaderName::from_static("x-voice-channels"), 1)
        .header(HeaderName::from_static("x-voice-format"), "s16le")
        .header(HeaderName::from_static("x-tts-sample-rate"), sample_rate)
        .header(HeaderName::from_static("x-tts-channels"), 1)
        .header(HeaderName::from_static("x-tts-format"), "s16le")
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap_or_else(|e| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference_failed",
                &e.to_string(),
            )
        })
}

/// Run the synthesis, sending frames as the codec decodes them.
///
/// Runs on the model thread. Every exit path sends a terminal frame: the daemon
/// treats a stream that stops without one as a failure, which is exactly right
/// for a crash but would be wrong for the ordinary end of an utterance.
fn stream_synthesis(
    model: Option<&mut QwenTts>,
    state: &Arc<AppState>,
    prepared: &Prepared,
    sample_rate: u32,
    tx: &tokio::sync::mpsc::Sender<Result<bytes::Bytes, std::io::Error>>,
) {
    let send = |bytes: Vec<u8>| tx.blocking_send(Ok(bytes::Bytes::from(bytes))).is_ok();

    let Some(model) = model else {
        let _ = send(frames::error_frame("model not loaded"));
        return;
    };

    let mut samples = 0_u64;
    let outcome = model.synthesize(
        prepared,
        || !state.cancelled.load(Ordering::SeqCst),
        |pcm| {
            samples += pcm.len() as u64;
            // A false here stops generation: either the daemon hung up, or the
            // channel is gone because the request was abandoned.
            frames::audio_frames(pcm).into_iter().all(&send)
        },
    );

    match outcome {
        Ok(Outcome::Finished) => {}
        // `done`, not `error`. The contract describes a cancel as terminating
        // with an error frame, and that reading fits a failure; this is not
        // one. The audio already sent is real speech the user heard, and the
        // stop was asked for. An error frame here would put a synthesis failure
        // in the log every time someone cancels. The sibling Kokoro backend
        // ends a cancelled utterance the same way.
        Ok(Outcome::Stopped) => {
            log::info!("synthesis stopped after {samples} samples");
            let _ = send(frames::done_frame());
            return;
        }
        Err(e) => {
            log::error!("synthesis failed: {e:#}");
            let _ = send(frames::error_frame(&format!("{e:#}")));
            return;
        }
    }

    // Nothing pronounceable in the request. A `done` here would report a
    // successful utterance the user never heard.
    if samples == 0 {
        let _ = send(frames::error_frame("the model produced no audio"));
        return;
    }

    // One mark for the whole utterance. The daemon has already split the text
    // into prosodic units, and the talker reports no alignment inside one, so
    // a finer span would be invented rather than measured.
    let duration_ms = samples * 1000 / u64::from(sample_rate);
    if !send(frames::mark_frame(0, duration_ms, 0, prepared.text_chars())) {
        return;
    }
    let _ = send(frames::done_frame());
}

/// Map a rejected request onto the status and code the contract names for it.
fn request_error(e: &RequestError) -> Response {
    let (status, code) = match e {
        RequestError::UnknownVoice(_) => (StatusCode::BAD_REQUEST, "unknown_voice"),
        RequestError::UnsupportedLanguage(_) => (StatusCode::BAD_REQUEST, "unsupported_language"),
        RequestError::Tokenize(_) => (StatusCode::INTERNAL_SERVER_ERROR, "inference_failed"),
    };
    json_error(status, code, &e.to_string())
}

/// The JSON error envelope: `message` is the contract's code, `detail` is for
/// the person reading the log.
fn json_error(status: StatusCode, code: &str, detail: &str) -> Response {
    (
        status,
        Json(json!({ "status": "error", "message": code, "detail": detail })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    /// A router over an empty backend directory: enough to exercise every
    /// route that does not need weights, which is every route but a successful
    /// load.
    fn app() -> (axum::Router, Arc<AppState>) {
        let state = Arc::new(AppState::new(PathBuf::from("/nonexistent")));
        (router(Arc::clone(&state)), state)
    }

    async fn call(app: axum::Router, req: Request<Body>) -> (StatusCode, Value) {
        let res = app.oneshot(req).await.expect("the router must answer");
        let status = res.status();
        let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .expect("a JSON body must be readable");
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    fn post(path: &str, body: &Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn ping_answers_pong() {
        let (app, _) = app();
        let req = Request::builder()
            .uri("/v1/ping")
            .body(Body::empty())
            .unwrap();
        let (status, body) = call(app, req).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "success");
        assert_eq!(body["message"], "pong");
    }

    /// A freshly spawned backend has been asked for nothing yet, and the daemon
    /// reads that state to decide whether to send a load.
    #[tokio::test]
    async fn status_starts_before_any_load() {
        let (app, _) = app();
        let req = Request::builder()
            .uri("/v1/status")
            .body(Body::empty())
            .unwrap();
        let (status, body) = call(app, req).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "success");
        assert_eq!(body["state"], "starting");
        assert!(body.get("model").is_none(), "no model has been asked for");
    }

    /// `phase`, `step` and `progress` are part of a load, and only of one: a
    /// sample taken just as the load ended must not bring them back.
    #[tokio::test]
    async fn status_reports_load_progress_only_while_loading() {
        use crate::progress::{Phase, Step};

        let (_, state) = app();
        let status = |state: &Arc<AppState>| {
            let req = Request::builder()
                .uri("/v1/status")
                .body(Body::empty())
                .unwrap();
            call(router(Arc::clone(state)), req)
        };
        let report = Report {
            phase: Some(Phase::InitialSetup),
            step: Some(Step::BuildingKernels),
            progress: Some(0.5),
        };
        state.set_state(LoadState::Loading(Report::default()));
        state.report(report);
        let (_, body) = status(&state).await;
        assert_eq!(body["state"], "loading");
        assert_eq!(body["phase"], "initial_setup");
        assert_eq!(body["step"], "building_kernels");
        assert_eq!(body["progress"], 0.5);

        state.set_state(LoadState::Preparing(Report::default()));
        state.report(report);
        let (_, body) = status(&state).await;
        assert_eq!(body["state"], "preparing");
        assert_eq!(body["phase"], "initial_setup");
        assert_eq!(body["step"], "building_kernels");
        assert_eq!(body["progress"], 0.5);

        for (done, name) in [
            (LoadState::Prepared, "prepared"),
            (
                LoadState::Ready {
                    model: "m".to_string(),
                    device: "cpu".to_string(),
                },
                "ready",
            ),
        ] {
            state.set_state(done);
            state.report(report);
            let (_, body) = status(&state).await;
            assert_eq!(body["state"], name);
            for field in ["phase", "step", "progress"] {
                assert!(body.get(field).is_none(), "{field} outside a load: {body}");
            }
        }
    }

    /// Waits until the state is no longer what `going` says it is, and returns it.
    async fn wait_until_not(state: &AppState, going: impl Fn(&LoadState) -> bool) -> LoadState {
        for _ in 0..500 {
            let now = state.state();
            if !going(&now) {
                return now;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("the state never moved on: {:?}", state.state());
    }

    /// Holds the model thread until the returned sender is dropped, so a job
    /// queued meanwhile stays queued.
    fn hold_the_model_thread(state: &AppState) -> std::sync::mpsc::Sender<()> {
        let (release, held) = std::sync::mpsc::channel::<()>();
        assert!(state.model.submit(move |_| {
            let _ = held.recv();
        }));
        release
    }

    /// Once a load has begun, there is nothing left for a prepare to build
    /// ahead of it.
    #[tokio::test]
    async fn a_prepare_is_refused_once_a_load_has_begun() {
        for begun in [
            LoadState::Loading(Report::default()),
            LoadState::Ready {
                model: "m".to_string(),
                device: "cpu".to_string(),
            },
        ] {
            let (app, state) = app();
            state.set_state(begun);
            let (status, body) = call(
                app,
                post(
                    "/v1/prepare",
                    &json!({ "name": "qwen3-tts-0.6b-custom-voice" }),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::CONFLICT);
            assert_eq!(body["message"], "already_loading");
        }
    }

    /// A prepare names the model it builds for as a load does, and is refused
    /// the same way without one.
    #[tokio::test]
    async fn a_prepare_without_a_model_name_is_refused() {
        let (app, state) = app();
        let (status, body) = call(app, post("/v1/prepare", &json!({ "device": "cuda" }))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["message"], "invalid_model");
        assert!(matches!(state.state(), LoadState::Starting));
    }

    /// A second load while one is in flight is refused with the contract's
    /// code, and leaves the first one's progress alone.
    #[tokio::test]
    async fn a_load_while_one_runs_is_refused() {
        use crate::progress::Step;

        let (app, state) = app();
        let running = Report {
            phase: Some(Phase::InitialSetup),
            step: Some(Step::LoadingWeights),
            progress: Some(0.5),
        };
        state.set_state(LoadState::Loading(running));
        let (status, body) = call(
            app,
            post(
                "/v1/load",
                &json!({ "name": "qwen3-tts-0.6b-custom-voice" }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["message"], "already_loading");
        match state.state() {
            LoadState::Loading(report) => assert_eq!(report, running),
            other => panic!("the running load lost its state: {other:?}"),
        }
    }

    /// A name goes on to be a path under `models/`, so a load and a prepare
    /// both refuse any but the models the manifest declares, before the state
    /// moves.
    #[tokio::test]
    async fn an_undeclared_model_is_refused_by_a_load_and_a_prepare() {
        for route in ["/v1/load", "/v1/prepare"] {
            for name in ["kokoro-82m", "../qwen3-tts-0.6b-custom-voice"] {
                let (app, state) = app();
                let (status, body) = call(app, post(route, &json!({ "name": name }))).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{route} {name}");
                assert_eq!(body["message"], "invalid_model", "{route} {name}");
                assert!(
                    matches!(state.state(), LoadState::Starting),
                    "{route} {name}"
                );
            }
        }
    }

    /// The list a name is checked against is the manifest's, model for model.
    #[test]
    fn the_declared_models_are_the_manifests() {
        let manifest = include_str!("../backend.toml");
        assert_eq!(crate::manifest_probe::model_names(manifest), MODELS);
    }

    /// A second prepare while one runs, or after it is done, is the same
    /// request answered again, and starts nothing.
    #[tokio::test]
    async fn a_repeated_prepare_is_accepted_and_starts_nothing() {
        for (already, name) in [
            (LoadState::Preparing(Report::default()), "preparing"),
            (LoadState::Prepared, "prepared"),
        ] {
            let (app, state) = app();
            state.set_state(already);
            let (status, body) = call(
                app,
                post(
                    "/v1/prepare",
                    &json!({ "name": "qwen3-tts-0.6b-custom-voice" }),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::ACCEPTED);
            assert_eq!(body["message"], "Preparing started");
            let (_, body) = call(
                router(Arc::clone(&state)),
                Request::builder()
                    .uri("/v1/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(body["state"], name);
        }
    }

    /// A prepare that cannot build is logged and forgotten: the backend goes
    /// back to waiting for a load, which builds whatever is missing itself.
    #[tokio::test]
    async fn a_failed_prepare_goes_back_to_starting() {
        let dir = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(dir.path().to_path_buf()));
        let (status, body) = call(
            router(Arc::clone(&state)),
            post(
                "/v1/prepare",
                &json!({ "name": "qwen3-tts-0.6b-custom-voice", "device": "cuda" }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(body["message"], "Preparing started");
        let ended = wait_until_not(&state, |now| matches!(now, LoadState::Preparing(_))).await;
        assert!(matches!(ended, LoadState::Starting), "{ended:?}");
    }

    /// A load sent while a prepare builds takes over its progress rather than
    /// starting from nothing, waits for it on the model thread, and is what the
    /// state reports once both are done.
    #[tokio::test]
    async fn a_load_during_a_prepare_waits_for_it_and_keeps_the_status() {
        use crate::progress::Step;

        let dir = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(dir.path().to_path_buf()));
        let app = router(Arc::clone(&state));
        let release = hold_the_model_thread(&state);
        let req = json!({ "name": "qwen3-tts-0.6b-custom-voice", "device": "cuda" });
        let (status, _) = call(app.clone(), post("/v1/prepare", &req)).await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let building = Report {
            phase: Some(Phase::InitialSetup),
            step: Some(Step::BuildingKernels),
            progress: Some(0.25),
        };
        state.report(building);

        let (status, _) = call(app, post("/v1/load", &req)).await;
        assert_eq!(status, StatusCode::ACCEPTED);
        match state.state() {
            LoadState::Loading(report) => assert_eq!(report, building),
            other => panic!("the load did not take the prepare over: {other:?}"),
        }

        // The prepare fails, which the load does not mind; the load then fails
        // on the missing files, and the prepare's ending does not overwrite it.
        drop(release);
        let ended = wait_until_not(&state, |now| matches!(now, LoadState::Loading(_))).await;
        assert!(matches!(ended, LoadState::Failed { .. }), "{ended:?}");
    }

    /// A load that panics reports what the panic said as its reason, from a
    /// `panic!` with a literal message or with arguments alike.
    #[test]
    fn a_panicked_load_reports_what_the_panic_said() {
        let reason = |run: fn()| {
            let panic = std::panic::catch_unwind(run).expect_err("it panics");
            panic_message(&*panic).to_string()
        };
        assert_eq!(reason(|| panic!("boom")), "boom");
        assert_eq!(reason(|| panic!("{} {}", "formatted", 1)), "formatted 1");
    }

    /// The daemon gates synthesis on `ready`, but a race is still possible, and
    /// the contract names the code it expects to see.
    #[tokio::test]
    async fn synthesize_before_a_load_is_not_ready() {
        let (app, _) = app();
        let (status, body) = call(app, post("/v1/synthesize", &json!({ "text": "hi" }))).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["message"], "not_ready");
    }

    #[tokio::test]
    async fn empty_text_is_refused_as_invalid_text() {
        let (app, _) = app();
        let (status, body) = call(app, post("/v1/synthesize", &json!({ "text": "   " }))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["message"], "invalid_text");
    }

    /// s16le is little-endian pairs scaled by 32768, and the full-scale
    /// negative sample is the one that reaches exactly -1.
    #[test]
    fn a_reference_clip_decodes_as_signed_little_endian_pairs() {
        use base64::Engine as _;
        let pcm: Vec<u8> = [0i16, 32767, -32768, -1]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let encoded = base64::engine::general_purpose::STANDARD.encode(&pcm);
        let samples = decode_reference(&encoded).expect("valid base64 of whole samples");
        assert_eq!(samples.len(), 4);
        assert!((samples[0] - 0.0).abs() < 1e-6);
        assert!((samples[1] - 0.999_969_5).abs() < 1e-6);
        assert!((samples[2] + 1.0).abs() < 1e-6);
        assert!((samples[3] + 0.000_030_5).abs() < 1e-6);
    }

    /// A clip that is not whole samples is a framing error, and reading it as
    /// one sample short would shift every sample after the first byte.
    #[test]
    fn a_clip_that_is_not_whole_samples_is_refused() {
        use base64::Engine as _;
        let odd = base64::engine::general_purpose::STANDARD.encode([1u8, 2, 3]);
        assert!(decode_reference(&odd).is_err());
        assert!(decode_reference("").is_err());
        assert!(decode_reference("not base64!!").is_err());
    }

    /// The voice id is the key the later synthesis sends, so a body without one
    /// is refused before any audio is decoded.
    #[tokio::test]
    async fn registering_without_a_voice_id_is_refused() {
        let (app, _) = app();
        let (status, body) = call(
            app,
            post(
                "/v1/voices",
                &json!({ "voice": "ryan", "channels": 1, "format": "s16le", "audio": "AAA=" }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["message"], "unknown_voice");
    }

    /// The daemon has already downmixed and converted, so a mismatch is a bug
    /// upstream rather than audio to reinterpret.
    #[tokio::test]
    async fn registering_stereo_or_float_audio_is_refused() {
        for body in [
            json!({ "voice": "voice:abc", "channels": 2, "format": "s16le", "audio": "AAA=" }),
            json!({ "voice": "voice:abc", "channels": 1, "format": "f32le", "audio": "AAA=" }),
        ] {
            let (app, _) = app();
            let (status, answer) = call(app, post("/v1/voices", &body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(answer["message"], "unknown_voice", "{body}");
        }
    }

    /// Registering before a load has nowhere to put the voice.
    #[tokio::test]
    async fn registering_before_a_load_is_not_ready() {
        let (app, _) = app();
        let (status, body) = call(
            app,
            post(
                "/v1/voices",
                &json!({
                    "voice": "voice:abc",
                    "sample_rate": 24000,
                    "channels": 1,
                    "format": "s16le",
                    "audio": "AAAAAA==",
                }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["message"], "not_ready");
    }

    /// The daemon's goal is that the backend not hold the voice, so releasing
    /// one it never had is success — including with no model loaded at all.
    #[tokio::test]
    async fn releasing_a_voice_that_was_never_registered_succeeds() {
        let (app, _) = app();
        let req = Request::builder()
            .method("DELETE")
            .uri("/v1/voices/voice%3Aabc")
            .body(Body::empty())
            .expect("a DELETE must build");
        let (status, body) = call(app, req).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "success");
    }

    /// A path segment that is not a cloned id never named a voice this backend
    /// could hold, and saying so beats a success that did nothing.
    #[tokio::test]
    async fn releasing_something_that_is_not_a_voice_id_is_refused() {
        let (app, _) = app();
        let req = Request::builder()
            .method("DELETE")
            .uri("/v1/voices/ryan")
            .body(Body::empty())
            .expect("a DELETE must build");
        let (status, body) = call(app, req).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["message"], "unknown_voice");
    }

    #[tokio::test]
    async fn a_body_without_text_is_refused() {
        let (app, _) = app();
        let (status, body) = call(app, post("/v1/synthesize", &json!({ "voice": "ryan" }))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["message"], "invalid_text");
    }

    /// Cancel is answered whether or not anything is running: the daemon sends
    /// it on any abandoned utterance and must not have to know which.
    #[tokio::test]
    async fn cancel_sets_the_flag_the_next_synthesis_clears() {
        let (app, state) = app();
        let (status, body) = call(app, post("/v1/cancel", &json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "success");
        assert!(state.cancelled.load(Ordering::SeqCst));
    }

    /// A load answers immediately and reports through `GET /v1/status`, so a
    /// backend directory with no weights in it still answers `202` here and
    /// fails afterwards.
    #[tokio::test]
    async fn a_load_is_accepted_before_the_weights_are_read() {
        let (app, state) = app();
        let (status, body) = call(
            app,
            post(
                "/v1/load",
                &json!({ "name": "qwen3-tts-0.6b-custom-voice" }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(body["status"], "success");
        assert!(matches!(
            state.state(),
            LoadState::Loading(_) | LoadState::Failed { .. }
        ));
    }

    /// The failure has to name the missing file: "load failed" alone leaves the
    /// user with nothing to act on, and this is the message the daemon shows.
    #[tokio::test]
    async fn a_load_with_no_weights_fails_with_the_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(dir.path().to_path_buf()));
        let app = router(Arc::clone(&state));
        let (status, _) = call(
            app,
            post(
                "/v1/load",
                &json!({ "name": "qwen3-tts-0.6b-custom-voice" }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);

        // The load runs on a blocking thread; give it a moment to fail.
        for _ in 0..200 {
            if let LoadState::Failed { reason } = state.state() {
                assert!(reason.contains("config.json"), "{reason}");
                assert!(reason.contains("models.files"), "{reason}");
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("the load never reported a failure: {:?}", state.state());
    }

    /// The header and the option name are two spellings of one contract, and
    /// nothing but this holds them together: the daemon forms the header from
    /// the manifest's `name`, so a rename here that stopped short of the
    /// manifest would read an option nobody sets.
    #[test]
    fn the_option_header_is_the_declared_option() {
        assert_eq!(
            DESCRIPTION_HEADERS,
            [
                format!("x-voice-option-{}", voices::DESCRIPTION_OPTION),
                format!("x-tts-option-{}", voices::DESCRIPTION_OPTION),
            ]
        );
    }

    /// The same contract for the sampling option, and the same reason to pin
    /// it: the daemon forms the header from the manifest's `name`.
    #[test]
    fn the_temperature_header_is_the_declared_option() {
        assert_eq!(
            TEMPERATURE_HEADERS,
            [
                format!("x-voice-option-{}", crate::model::TEMPERATURE_OPTION),
                format!("x-tts-option-{}", crate::model::TEMPERATURE_OPTION),
            ]
        );
    }

    /// And for the speaking style.
    #[test]
    fn the_style_header_is_the_declared_option() {
        assert_eq!(
            STYLE_HEADERS,
            [
                format!("x-voice-option-{}", voices::STYLE_OPTION),
                format!("x-tts-option-{}", voices::STYLE_OPTION),
            ]
        );
    }

    /// Read under either name, trimmed, and as nothing at all when it is blank or absent.
    #[test]
    fn a_speaking_style_is_read_under_either_name() {
        let style = |name: &'static str, value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(HeaderName::from_static(name), value.parse().unwrap());
            configured_style(&headers)
        };
        for name in STYLE_HEADERS {
            assert_eq!(style(name, " Slowly. ").as_deref(), Some("Slowly."));
            assert_eq!(style(name, "   "), None);
            assert_eq!(style(name, ""), None);
        }
        assert_eq!(style(DESCRIPTION_HEADERS[0], "A hoarse pirate."), None);
        assert_eq!(configured_style(&HeaderMap::new()), None);
    }

    /// The daemon puts an option's text into the header as it is, so one that is not English
    /// arrives as UTF-8 rather than escaped.
    #[test]
    fn an_option_in_any_script_arrives_as_itself() {
        for text in ["Ruhig und natürlich.", "用温柔的语气慢慢说。"] {
            let mut headers = HeaderMap::new();
            for name in [STYLE_HEADERS[0], DESCRIPTION_HEADERS[0]] {
                headers.insert(
                    HeaderName::from_static(name),
                    axum::http::HeaderValue::from_str(text).unwrap(),
                );
            }
            assert_eq!(configured_style(&headers).as_deref(), Some(text));
            assert_eq!(configured_voice(&headers).as_deref(), Some(text));
        }
    }

    fn with_temperature(value: Option<&str>) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Some(value) = value {
            headers.insert(
                HeaderName::from_static(TEMPERATURE_HEADERS[0]),
                value.parse().expect("a test header value must be valid"),
            );
        }
        headers
    }

    /// An option the user has not set is no header at all, which has to leave
    /// the checkpoint's own temperature alone rather than resolve to some
    /// number this crate picked.
    #[test]
    fn no_temperature_header_overrides_nothing() {
        assert_eq!(configured_temperature(&HeaderMap::new()), None);
        assert_eq!(configured_temperature(&with_temperature(Some("   "))), None);
    }

    #[test]
    fn a_declared_temperature_arrives_as_a_number() {
        assert_eq!(
            configured_temperature(&with_temperature(Some("0.7"))),
            Some(0.7)
        );
    }

    /// The daemon holds the dropdown, so this only sees a value stored before
    /// the ladder was last edited or one written by hand. Either way the
    /// checkpoint's own temperature is the safe answer, not a clamp to the
    /// nearest end, which would speak at a setting nobody chose.
    #[test]
    fn a_temperature_off_the_ladder_is_refused() {
        assert_eq!(configured_temperature(&with_temperature(Some("0.0"))), None);
        assert_eq!(configured_temperature(&with_temperature(Some("12"))), None);
        assert_eq!(
            configured_temperature(&with_temperature(Some("warm"))),
            None
        );
    }

    fn with_description(description: Option<&str>) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Some(value) = description {
            headers.insert(
                HeaderName::from_static(DESCRIPTION_HEADERS[0]),
                value.parse().expect("a test header value must be valid"),
            );
        }
        headers
    }

    #[test]
    fn a_written_description_arrives_as_itself() {
        let headers = with_description(Some("A hoarse pirate."));
        assert_eq!(
            configured_voice(&headers).as_deref(),
            Some("A hoarse pirate.")
        );
    }

    /// A daemon from before the `x-voice-*` names sends only the `x-tts-*` one,
    /// and its description is read all the same.
    #[test]
    fn a_description_under_the_former_name_is_read() {
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static(DESCRIPTION_HEADERS[1]),
            "A hoarse pirate.".parse().unwrap(),
        );
        assert_eq!(
            configured_voice(&headers).as_deref(),
            Some("A hoarse pirate.")
        );
    }

    /// The same for the sampling option.
    #[test]
    fn a_temperature_under_the_former_name_is_read() {
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static(TEMPERATURE_HEADERS[1]),
            "1.1".parse().unwrap(),
        );
        assert_eq!(configured_temperature(&headers), Some(1.1));
    }

    /// The daemon omits the header for an option the user has not set, which is
    /// most requests to most backends.
    #[test]
    fn no_option_header_configures_no_voice() {
        assert_eq!(configured_voice(&HeaderMap::new()), None);
    }

    /// A field cleared back to empty is the field left alone, not an
    /// instruction to describe nothing — Custom has to fall back to the default
    /// rather than prompt the model with a blank.
    #[test]
    fn a_blank_description_configures_no_voice() {
        assert_eq!(configured_voice(&with_description(Some("   "))), None);
    }

    /// A header this backend does not read must not disturb the one it does.
    #[test]
    fn an_unrelated_option_header_is_left_alone() {
        let mut headers = with_description(Some("A hoarse pirate."));
        headers.insert(
            HeaderName::from_static("x-voice-option-request_timeout_seconds"),
            "30".parse().unwrap(),
        );
        assert_eq!(
            configured_voice(&headers).as_deref(),
            Some("A hoarse pirate.")
        );
    }

    /// Bytes that are not text are read as no value at all, so Custom falls
    /// back to the default rather than the request failing over a header.
    #[test]
    fn a_header_that_is_not_text_is_read_as_unset() {
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static(DESCRIPTION_HEADERS[0]),
            axum::http::HeaderValue::from_bytes(&[0xff, 0xfe]).unwrap(),
        );
        assert_eq!(configured_voice(&headers), None);
    }

    /// The option only reaches the model through a request, so a synthesize
    /// carrying it must still be refused before a model is loaded rather than
    /// failing somewhere further in.
    #[tokio::test]
    async fn a_configured_voice_does_not_make_an_unloaded_backend_ready() {
        let (app, _) = app();
        let mut req = post("/v1/synthesize", &json!({ "text": "Hello." }));
        req.headers_mut().insert(
            HeaderName::from_static(DESCRIPTION_HEADERS[0]),
            "A hoarse pirate.".parse().unwrap(),
        );
        let (status, body) = call(app, req).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["message"], "not_ready");
    }

    #[tokio::test]
    async fn a_malformed_load_body_is_refused() {
        let (app, _) = app();
        let req = Request::builder()
            .method("POST")
            .uri("/v1/load")
            .header("content-type", "application/json")
            .body(Body::from("{ not json"))
            .unwrap();
        let (status, _) = call(app, req).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
}
