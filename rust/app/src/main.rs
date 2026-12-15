//! `ktp-ocr`: reads the fields of an Indonesian identity card (KTP) from a photo, over HTTP.

mod config;
mod geometry;
mod http;
mod image_ops;
mod ocr;
mod pipeline;
mod variants;
mod yolo;

use ktp_text::port::text;

use std::net::SocketAddr;

use axum::Router;
use axum::serve::ListenerExt;

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let [_, command, path] = args.as_slice()
        && (command == "ocr" || command == "detect")
    {
        let path = std::path::Path::new(path);
        let printed = if command == "ocr" {
            pipeline::print_lines(path)
        } else {
            pipeline::print_boxes(path)
        };
        if let Err(error) = printed {
            eprintln!("ktp-ocr: {error:#}");
            std::process::exit(1);
        }
        return;
    }
    let app = match load() {
        Ok(app) => app,
        Err(error) => {
            eprintln!("ktp-ocr: {error:#}");
            std::process::exit(1);
        }
    };
    http::install(app);
    // FastAPI, which this replaces, puts no limit on a request body; neither does this. Of an
    // uploaded file only `KTP_MAX_UPLOAD_MB` plus one byte are kept in memory.
    let app = Router::new()
        .fallback(http::handle)
        .layer(axum::extract::DefaultBodyLimit::disable());
    let port = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8000);
    let listener = match tokio::net::TcpListener::bind(SocketAddr::from(([0, 0, 0, 0], port))).await
    {
        Ok(listener) => listener,
        Err(error) => {
            eprintln!("ktp-ocr: binding port {port}: {error}");
            std::process::exit(1);
        }
    };
    println!("listening on 0.0.0.0:{port}");
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    let serving = axum::serve(listener, app).with_graceful_shutdown(shutdown_signal());
    if let Err(error) = serving.await {
        eprintln!("ktp-ocr: {error}");
        std::process::exit(1);
    }
}

/// The settings and the three models, read once at start. Without a usable API key the
/// server does not start.
fn load() -> anyhow::Result<http::App> {
    let config = config::Config::load()?;
    let started = std::time::Instant::now();
    let models = pipeline::Models::load(&config)?;
    println!(
        "models loaded from {} in {:.0} ms (detector threads: {}, API keys: {})",
        config.model_dir.display(),
        started.elapsed().as_secs_f64() * 1000.0,
        config.detector_threads,
        config.api_keys.len(),
    );
    Ok(http::App { config, models })
}

/// Ends when the process is asked to stop (Ctrl-C, or SIGTERM from Docker).
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let Ok(mut term) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        else {
            let _ = tokio::signal::ctrl_c().await;
            return;
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
