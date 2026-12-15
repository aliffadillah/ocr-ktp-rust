//! The HTTP surface of `app/main.py`: `/health` and `/ktp/extract`, with the statuses and
//! JSON bodies FastAPI gives.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use axum::extract::{FromRequest, Multipart, Request};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::config::Config;
use crate::pipeline::{self, Models};

/// `ALLOWED` in `app/main.py`: the content types an upload may have.
const ALLOWED: [&str; 3] = ["image/jpeg", "image/png", "image/webp"];

pub struct App {
    pub config: Config,
    pub models: Models,
}

static APP: OnceLock<Arc<App>> = OnceLock::new();

/// Makes the loaded models and settings the ones every request uses.
pub fn install(app: App) {
    let _ = APP.set(Arc::new(app));
}

fn json_response(status: StatusCode, body: &Value) -> Response {
    let mut response = (status, body.to_string()).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

fn detail(status: StatusCode, message: &str) -> Response {
    json_response(status, &json!({ "detail": message }))
}

fn method_not_allowed(allow: &'static str) -> Response {
    let mut response = detail(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed");
    response
        .headers_mut()
        .insert(header::ALLOW, HeaderValue::from_static(allow));
    response
}

/// What Starlette answers when the handler raises.
fn server_error() -> Response {
    (StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error").into_response()
}

/// `require_api_key`: the 401 FastAPI answers without a valid `X-API-Key`.
fn check_key(app: &App, req: &Request) -> Result<(), Response> {
    // Starlette reads header bytes as Latin-1, and the key is compared as UTF-8.
    let key: Option<String> = req
        .headers()
        .get("x-api-key")
        .map(|value| value.as_bytes().iter().map(|&b| char::from(b)).collect());
    if key.is_some_and(|key| !key.is_empty() && app.config.key_is_valid(&key)) {
        return Ok(());
    }
    let mut response = detail(StatusCode::UNAUTHORIZED, "API key tidak valid");
    response
        .headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("ApiKey"));
    Err(response)
}

/// What the body holds under `file`.
enum Upload {
    /// A file part: its `Content-Type` header as sent, and its bytes up to one past `limit`.
    File(Option<String>, Vec<u8>),
    /// A plain form value, which FastAPI refuses.
    Text(String),
}

/// The last `file` field of a multipart body, `None` when the body has none or is not
/// multipart. A file is kept only up to one byte past `limit`: enough to know that it is
/// too large. `Err` is the message of the 400 Starlette answers to a body it cannot parse.
async fn read_upload(req: Request, limit: usize) -> Result<Option<Upload>, &'static str> {
    let multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|kind| {
            let kind = kind.trim_start().to_ascii_lowercase();
            kind.starts_with("multipart/form-data")
        });
    let Ok(mut form) = Multipart::from_request(req, &()).await else {
        return if multipart {
            Err("Missing boundary in multipart.")
        } else {
            Ok(None)
        };
    };
    let mut upload = None;
    loop {
        let mut field = match form.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => return Ok(upload),
            Err(_) => return Err("Invalid multipart data."),
        };
        if field.name() != Some("file") {
            continue;
        }
        if field.file_name().is_none() {
            let Ok(text) = field.text().await else {
                return Ok(None);
            };
            upload = Some(Upload::Text(text));
            continue;
        }
        let kind = field
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let mut data = Vec::new();
        loop {
            match field.chunk().await {
                Ok(Some(chunk)) => {
                    let room = (limit + 1).saturating_sub(data.len());
                    data.extend_from_slice(&chunk[..chunk.len().min(room)]);
                }
                Ok(None) => break,
                // A body cut off inside the file: Starlette drops the part.
                Err(_) => return Ok(None),
            }
        }
        upload = Some(Upload::File(kind, data));
    }
}

/// The 422 FastAPI answers when the body has no usable `file`.
fn no_file(upload: Option<Upload>) -> Response {
    let error = match upload {
        Some(Upload::Text(text)) => json!({
            "type": "value_error", "loc": ["body", "file"],
            "msg": "Value error, Expected UploadFile, received: <class 'str'>",
            "input": text, "ctx": { "error": {} },
        }),
        _ => json!({
            "type": "missing", "loc": ["body", "file"],
            "msg": "Field required", "input": null,
        }),
    };
    json_response(
        StatusCode::UNPROCESSABLE_ENTITY,
        &json!({ "detail": [error] }),
    )
}

/// Requests to `/ktp/extract` so far, to tell their log lines apart.
static REQUESTS: AtomicU64 = AtomicU64::new(0);

/// `POST /ktp/extract`, with one log line for each request: its status, the size of the
/// upload, and for a photo that was read what the models did and how long they took.
/// The log never holds a value read from a card: that is personal data.
async fn extract(app: Arc<App>, req: Request) -> Response {
    let id = REQUESTS.fetch_add(1, Ordering::Relaxed) + 1;
    let started = Instant::now();
    let (response, note) = extract_logged(app, req).await;
    let total = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "extract id={id} status={} total_ms={total:.0}{note}",
        response.status().as_u16()
    );
    response
}

/// The answer, and what the log says about it after the status.
async fn extract_logged(app: Arc<App>, req: Request) -> (Response, String) {
    // FastAPI parses the form before it checks the key: a body it cannot parse is a 400
    // even without one.
    let key = check_key(&app, &req);
    let megabytes = app.config.max_upload_mb;
    // A limit below zero refuses every upload, as the original's `read(limit + 1)` does.
    let limit = usize::try_from(megabytes.saturating_mul(1024 * 1024)).ok();
    let upload = match read_upload(req, limit.unwrap_or(0)).await {
        Ok(upload) => upload,
        Err(message) => {
            let note = " reason=bad_multipart".to_owned();
            return (detail(StatusCode::BAD_REQUEST, message), note);
        }
    };
    if let Err(response) = key {
        return (response, " reason=bad_key".to_owned());
    }
    let (kind, data) = match upload {
        Some(Upload::File(kind, data)) => (kind, data),
        other => return (no_file(other), " reason=no_file".to_owned()),
    };
    if !kind.is_some_and(|kind| ALLOWED.contains(&kind.as_str())) {
        let response = detail(StatusCode::UNSUPPORTED_MEDIA_TYPE, "gunakan JPEG/PNG/WEBP");
        return (response, " reason=file_type".to_owned());
    }
    if limit.is_none_or(|limit| data.len() > limit) {
        let response = detail(
            StatusCode::PAYLOAD_TOO_LARGE,
            &format!("maksimal {megabytes} MB"),
        );
        return (response, " reason=too_large".to_owned());
    }
    let bytes = data.len();
    if data.is_empty() {
        // `cv2.imdecode` raises on an empty buffer, and nothing catches it.
        return (server_error(), " reason=empty_file".to_owned());
    }
    let worker = Arc::clone(&app);
    let extracted = tokio::task::spawn_blocking(move || {
        let started = Instant::now();
        let Some(img) = pipeline::decode_image(&data) else {
            return Ok(None);
        };
        let decode_ms = started.elapsed().as_secs_f64() * 1000.0;
        let extracted = worker.models.extract(img, &worker.config)?;
        Ok::<_, anyhow::Error>(Some((extracted, decode_ms)))
    })
    .await;
    let (extracted, decode_ms) = match extracted {
        Ok(Ok(Some(done))) => done,
        Ok(Ok(None)) => {
            let response = detail(
                StatusCode::UNPROCESSABLE_ENTITY,
                "file bukan gambar yang valid",
            );
            return (response, format!(" bytes={bytes} reason=not_an_image"));
        }
        Ok(Err(error)) => {
            // The error names a step, never a value read.
            let note = format!(" bytes={bytes} reason=failed error=\"{error:#}\"");
            return (server_error(), note);
        }
        Err(_) => return (server_error(), format!(" bytes={bytes} reason=panicked")),
    };
    let note = log_note(bytes, decode_ms, &extracted);
    let mut fields = Map::new();
    for (name, field) in extracted.fields {
        fields.insert(name, json!(field));
    }
    let body = json!({ "fields": fields, "warnings": extracted.warnings });
    (json_response(StatusCode::OK, &body), note)
}

/// The log's account of a photo that was read: counts and times, no values.
fn log_note(bytes: usize, decode_ms: f64, extracted: &pipeline::Extracted) -> String {
    let s = extracted.stats;
    let count = |keep: fn(&pipeline::Field) -> bool| {
        extracted.fields.iter().filter(|(_, f)| keep(f)).count()
    };
    format!(
        " bytes={bytes} image={}x{} turned={} detected={}/{} valid={} needs_review={} \
         warnings={} detector_runs={} ocr_runs={} nik_reads={} decode_ms={decode_ms:.0} \
         detect_ms={:.0} ocr_ms={:.0}",
        s.width,
        s.height,
        s.turned,
        s.detected,
        extracted.fields.len(),
        count(|f| f.valid),
        count(|f| f.needs_review),
        extracted.warnings.len(),
        s.detector_runs,
        s.ocr_runs,
        s.nik_reads,
        s.detect_ms,
        s.ocr_ms,
    )
}

/// Which route a decoded path belongs to, as Starlette matches it.
#[derive(Debug, PartialEq)]
enum Route {
    Health,
    Extract,
}

fn route(path: &str) -> Option<Route> {
    match path {
        "/health" => Some(Route::Health),
        "/ktp/extract" => Some(Route::Extract),
        _ => None,
    }
}

/// Starlette's answer to a path with a trailing slash whose route has none: a 307 to it.
fn redirect_without_slash(req: &Request, path: &str) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");
    let query = req
        .uri()
        .query()
        .map(|q| format!("?{q}"))
        .unwrap_or_default();
    let target = format!("http://{host}{path}{query}");
    let mut response = StatusCode::TEMPORARY_REDIRECT.into_response();
    if let Ok(location) = HeaderValue::from_str(&target) {
        response.headers_mut().insert(header::LOCATION, location);
    }
    response
}

/// Answers one request as the original does.
pub async fn handle(req: Request) -> Response {
    let Some(app) = APP.get().cloned() else {
        return server_error();
    };
    let raw = req.uri().path().to_owned();
    let path = percent_encoding::percent_decode_str(&raw)
        .decode_utf8_lossy()
        .into_owned();
    let method = req.method().clone();
    let Some(found) = route(&path) else {
        return match path.strip_suffix('/') {
            Some(without) if route(without).is_some() => {
                redirect_without_slash(&req, raw.strip_suffix('/').unwrap_or(&raw))
            }
            _ => detail(StatusCode::NOT_FOUND, "Not Found"),
        };
    };
    match found {
        Route::Health if method == Method::GET => {
            json_response(StatusCode::OK, &json!({ "status": "ok" }))
        }
        Route::Health => method_not_allowed("GET"),
        Route::Extract if method == Method::POST => extract(app, req).await,
        Route::Extract => method_not_allowed("POST"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_match_whole_paths() {
        assert_eq!(route("/health"), Some(Route::Health));
        assert_eq!(route("/ktp/extract"), Some(Route::Extract));
        assert_eq!(route("/ktp/extract/"), None);
        assert_eq!(route("/ktp"), None);
        assert_eq!(route("/"), None);
    }

    #[test]
    fn a_missing_file_and_a_text_value_are_told_apart() {
        async fn body(response: Response) -> Value {
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            serde_json::from_slice(&bytes).unwrap()
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let missing = runtime.block_on(body(no_file(None)));
        assert_eq!(missing["detail"][0]["type"], "missing");
        assert_eq!(missing["detail"][0]["loc"], json!(["body", "file"]));
        let text = runtime.block_on(body(no_file(Some(Upload::Text("hello".into())))));
        assert_eq!(text["detail"][0]["type"], "value_error");
        assert_eq!(text["detail"][0]["input"], "hello");
        let keys: Vec<&String> = text["detail"][0].as_object().unwrap().keys().collect();
        assert_eq!(keys, ["type", "loc", "msg", "input", "ctx"]);
    }

    #[test]
    fn the_log_holds_counts_and_times_but_no_values() {
        let field = |value: &str, valid: bool| pipeline::Field {
            value: Some(value.to_owned()),
            confidence: 0.9,
            valid,
            needs_review: !valid,
            note: None,
            raw: Some(value.to_owned()),
        };
        let extracted = pipeline::Extracted {
            fields: vec![
                ("nama".to_owned(), field("BUDI SANTOSO", true)),
                ("nik".to_owned(), field("350821", false)),
            ],
            warnings: vec!["nik diperbaiki".to_owned()],
            stats: pipeline::Stats {
                width: 1820,
                height: 1146,
                turned: 90,
                detector_runs: 4,
                detected: 2,
                ocr_runs: 3,
                nik_reads: 2,
                detect_ms: 80.4,
                ocr_ms: 150.6,
            },
        };
        assert_eq!(
            log_note(4096, 12.3, &extracted),
            " bytes=4096 image=1820x1146 turned=90 detected=2/2 valid=1 needs_review=1 \
             warnings=1 detector_runs=4 ocr_runs=3 nik_reads=2 decode_ms=12 detect_ms=80 \
             ocr_ms=151"
        );
        let note = log_note(4096, 12.3, &extracted);
        assert!(!note.contains("BUDI") && !note.contains("350821"));
    }

    #[test]
    fn only_three_image_types_are_allowed() {
        assert!(ALLOWED.contains(&"image/webp"));
        assert!(!ALLOWED.contains(&"image/gif"));
        assert!(!ALLOWED.contains(&"image/png; charset=binary"));
    }
}
