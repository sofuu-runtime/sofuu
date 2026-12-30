//! Static preview server: serves the build output with ETag/gzip and API/AI routes.

use std::io::Write;
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::Duration;

use flate2::write::GzEncoder;
use flate2::Compression;

use sofuu_core::frontend::ai_worker::{ai_configured, AiWorker};

use crate::config::LoadedConfig;
use crate::dev;
use crate::http::{self, Request, Response};
use crate::router::{scan_routes, RouteTable};
use crate::ssr;
use crate::util;

#[derive(Debug, Clone)]
pub struct PreviewOptions {
    pub root: PathBuf,
    /// `Some(0)` asks the OS for an ephemeral port; `None` uses sofuu.web.json.
    pub port: Option<u16>,
    pub host: String,
    pub mock: bool,
    pub model: Option<PathBuf>,
    pub out: Option<PathBuf>,
}

fn cache_control(url: &str) -> &'static str {
    if url.starts_with("/assets/")
        || url.starts_with("/_sofuu/chunks/")
        || url.contains(".min.")
        || url.contains("-hash-")
    {
        "public, max-age=31536000, immutable"
    } else if url.ends_with(".html") || url == "/" {
        "no-cache"
    } else {
        "public, max-age=0, must-revalidate"
    }
}

fn compress(body: &[u8]) -> Option<Vec<u8>> {
    let mut e = GzEncoder::new(Vec::new(), Compression::default());
    e.write_all(body).ok()?;
    e.finish().ok()
}

/// Parse a single `Range: bytes=start-end` header into an inclusive range.
fn parse_range(header: &str, total: usize) -> Result<(usize, usize), ()> {
    let spec = header.trim().strip_prefix("bytes=").ok_or(())?;
    let spec = spec.split(',').next().unwrap_or("").trim();
    let (a, b) = spec.split_once('-').ok_or(())?;
    if a.trim().is_empty() {
        let n: usize = b.trim().parse().map_err(|_| ())?;
        if n == 0 || total == 0 {
            return Err(());
        }
        let len = n.min(total);
        return Ok((total - len, total - 1));
    }
    let start: usize = a.trim().parse().map_err(|_| ())?;
    if start >= total {
        return Err(());
    }
    let end = if b.trim().is_empty() {
        total - 1
    } else {
        b.trim().parse::<usize>().map_err(|_| ())?.min(total - 1)
    };
    if end < start {
        return Err(());
    }
    Ok((start, end))
}

fn serve_out_file(
    out_dir: &std::path::Path,
    file: &std::path::Path,
    url: &str,
    req: &Request,
) -> Option<Response> {
    if !file.is_file() || !util::is_within(out_dir, file) {
        return None;
    }
    let bytes = std::fs::read(file).ok()?;
    let cc = cache_control(url);
    let hash = util::hex(&util::sha1(&bytes));
    let mut etag = format!("\"{}\"", &hash[..16]);
    if let Some(range_header) = req.header("range") {
        let total = bytes.len();
        let mut r = match parse_range(range_header, total) {
            Ok((start, end)) => {
                let mut r =
                    Response::bytes(206, util::mime_for_path(url), bytes[start..=end].to_vec());
                r.set_header(
                    "content-range",
                    &format!("bytes {}-{}/{}", start, end, total),
                );
                r
            }
            Err(()) => {
                let mut r = Response::new(416);
                r.set_header("content-range", &format!("bytes */{}", total));
                r
            }
        };
        r.set_header("etag", &etag);
        r.set_header("cache-control", cc);
        r.set_header("accept-ranges", "bytes");
        return Some(r);
    }
    let ext = file
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let compressible = !matches!(
        ext.as_str(),
        "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "ico"
            | "woff"
            | "woff2"
            | "mp4"
            | "webm"
            | "zip"
            | "gz"
    );
    let wants_gzip = compressible
        && bytes.len() > 256
        && req
            .header("accept-encoding")
            .map(|h| h.to_ascii_lowercase().contains("gzip"))
            .unwrap_or(false);
    if wants_gzip {
        etag = format!("\"{}-gz\"", &hash[..16]);
    }
    if let Some(inm) = req.header("if-none-match") {
        for t in inm.split(',') {
            let t = t.trim();
            if t == etag || t == "*" || t.trim_matches('"') == etag.trim_matches('"') {
                let mut r = Response::new(304);
                r.set_header("etag", &etag);
                r.set_header("cache-control", cc);
                r.set_header("vary", "accept-encoding");
                return Some(r);
            }
        }
    }
    let mut body = bytes.clone();
    let mut gz = false;
    if wants_gzip {
        if let Some(c) = compress(&bytes) {
            body = c;
            gz = true;
        }
    }
    let mut r = Response::bytes(200, util::mime_for_path(url), body);
    r.set_header("etag", &etag);
    r.set_header("cache-control", cc);
    r.set_header("vary", "accept-encoding");
    r.set_header("accept-ranges", "bytes");
    if gz {
        r.set_header("content-encoding", "gzip");
    }
    Some(r)
}

fn serve_built(cfg: &LoadedConfig, req: &Request) -> Option<Response> {
    let decoded = util::percent_decode(&req.path);
    if decoded.contains("..") || decoded.contains('\0') {
        return None;
    }
    let out = &cfg.out_dir;
    let rel = decoded.trim_start_matches('/');
    if rel.is_empty() {
        return serve_out_file(out, &out.join("index.html"), "/index.html", req);
    }
    if decoded.ends_with('/') {
        return serve_out_file(
            out,
            &out.join(rel).join("index.html"),
            &format!("/{}index.html", rel),
            req,
        );
    }
    let direct = out.join(rel);
    if direct.is_file() {
        return serve_out_file(out, &direct, &format!("/{}", rel), req);
    }
    let idx = out.join(rel).join("index.html");
    if idx.is_file() {
        return serve_out_file(out, &idx, &format!("/{}/index.html", rel), req);
    }
    let html = out.join(format!("{}.html", rel));
    if html.is_file() {
        return serve_out_file(out, &html, &format!("/{}.html", rel), req);
    }
    None
}

pub fn handle_preview_request(cfg: &LoadedConfig, routes: &RouteTable, req: &Request) -> Response {
    dispatch_preview_request(cfg, routes, req, true)
}

pub(crate) fn dispatch_preview_request(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    req: &Request,
    allow_middleware: bool,
) -> Response {
    let method = req.method.to_ascii_uppercase();
    let path = req.path.clone();

    if allow_middleware && (!path.starts_with("/_sofuu/") || path.starts_with("/_sofuu/action/")) {
        match crate::api::run_middleware(cfg, routes, req) {
            crate::api::MiddlewareOutcome::Next => {}
            crate::api::MiddlewareOutcome::Response(out) => return dev::api_outcome_response(out),
            crate::api::MiddlewareOutcome::Rewrite(url) => {
                let rewritten = dev::rewrite_request(req, &url);
                return dispatch_preview_request(cfg, routes, &rewritten, false);
            }
        }
    }

    if let Some(r) = crate::proxy::try_proxy(cfg, req) {
        return r;
    }

    if method == "OPTIONS" && path.starts_with("/api/") {
        let mut r = Response::new(204);
        r.set_header("access-control-allow-origin", "*");
        r.set_header("access-control-allow-methods", "GET, POST, OPTIONS");
        r.set_header(
            "access-control-allow-headers",
            "Content-Type, Authorization",
        );
        return r;
    }

    if path.starts_with("/_sofuu/action/") {
        return dev::handle_action_request(cfg, routes, req);
    }

    if path.starts_with("/_sofuu/") {
        // Built chunks/modules win; preview still falls back to the live
        // virtual modules so dynamic routes can hydrate from source.
        if let Some(r) = serve_built(cfg, req) {
            return r;
        }
        return dev::virtual_response(cfg, routes, &req.target);
    }

    if let Some(m) = routes.match_api(&path) {
        let a = &routes.apis[m.index];
        let allowed = a.methods.is_empty()
            || a.methods.iter().any(|x| x.eq_ignore_ascii_case(&method))
            || (method == "HEAD" && a.methods.iter().any(|x| x.eq_ignore_ascii_case("GET")));
        if !allowed {
            let allow = a.methods.join(", ");
            let mut r = Response::json_error(
                405,
                "E_API_METHOD",
                &format!("Method {} is not allowed for {}", method, path),
            );
            r.set_header("allow", allow);
            return r;
        }
        let out = crate::api::run_api(cfg, routes, a, req, &m.params);
        return dev::api_outcome_response(out);
    }
    if path.starts_with("/api/") {
        return Response::json_error(404, "E_API_404", &format!("No API route matches {}", path));
    }

    if method == "GET" || method == "HEAD" {
        if let Some(r) = serve_built(cfg, req) {
            return r;
        }
        if let Some(m) = routes.match_page(&path) {
            return dev::render_page_response(
                cfg,
                routes,
                &routes.pages[m.index],
                req,
                &m.params,
                false,
            );
        }
        if let Some(mut r) = serve_out_file(
            &cfg.out_dir,
            &cfg.out_dir.join("404.html"),
            "/404.html",
            req,
        ) {
            if r.status == 200 {
                r.status = 404;
            }
            return r;
        }
        let mut r = Response::html(404, ssr::error_document(404, "", false));
        r.set_header("cache-control", "no-cache");
        return r;
    }
    Response::json_error(
        405,
        "E_METHOD",
        &format!("Method {} is not supported", method),
    )
}

pub fn serve_preview(opts: &PreviewOptions) -> Result<(), String> {
    let mut cfg = LoadedConfig::load(&opts.root);
    crate::qjs::configure_policy_file(cfg.policy_file_path())?;
    if let Some(o) = &opts.out {
        cfg.out_dir = if o.is_absolute() {
            o.clone()
        } else {
            cfg.root.join(o)
        };
    }
    if !cfg.out_dir.is_dir() {
        return Err(format!(
            "sofuu-web: no build output found at {}. Run sofuu web build first (or pass --out <dir>).",
            cfg.out_dir.display()
        ));
    }
    let routes = scan_routes(&cfg);
    let host = if opts.host.trim().is_empty() {
        cfg.host().to_string()
    } else {
        opts.host.clone()
    };
    let port = match opts.port {
        Some(p) => p,
        None => cfg.port(),
    };
    let listener = TcpListener::bind((host.as_str(), port))
        .map_err(|e| format!("sofuu-web: cannot bind {}:{}: {}", host, port, e))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let url = format!("http://{}:{}", host, addr.port());
    println!("Sofuu web preview server: {}", url);
    println!("  out: {}", cfg.out_dir.display());
    if opts.mock {
        println!("  AI: opt-in mock stream (--mock)");
    }

    let mut ai: Option<AiWorker> = if opts.mock {
        None
    } else if ai_configured(opts.model.as_deref(), &cfg.root) {
        match AiWorker::spawn(opts.model.as_deref(), &cfg.root) {
            Ok(w) => Some(w),
            Err(e) => {
                eprintln!(
                    "sofuu-web: AI worker not started: [{}] {}",
                    e.code, e.message
                );
                None
            }
        }
    } else {
        None
    };

    crate::aot::install_stop_handler();
    let _ = listener.set_nonblocking(true);
    while let Some(mut stream) = crate::aot::next_connection(&listener) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
        let req = match http::read_request(&mut stream) {
            Ok(Some(r)) => r,
            _ => continue,
        };
        if dev::try_handle_ai_stream(&mut stream, &req, &routes, &ai, opts.mock) {
            continue;
        }
        // Streaming SSR + middleware composition (same rules as dev).
        if req.method.eq_ignore_ascii_case("GET")
            && !req.path.starts_with("/_sofuu/")
            && !req.path.starts_with("/api/")
        {
            if routes.middleware.is_some() {
                match crate::api::run_middleware(&cfg, &routes, &req) {
                    crate::api::MiddlewareOutcome::Next => {
                        if crate::ssr_stream::try_handle_streaming(
                            &mut stream, &cfg, &routes, &req,
                        ) {
                            continue;
                        }
                        let resp = dispatch_preview_request(&cfg, &routes, &req, false);
                        let _ = resp.write_to(&mut stream, false);
                        continue;
                    }
                    crate::api::MiddlewareOutcome::Rewrite(url) => {
                        let rewritten = dev::rewrite_request(&req, &url);
                        if crate::ssr_stream::try_handle_streaming(
                            &mut stream, &cfg, &routes, &rewritten,
                        ) {
                            continue;
                        }
                        let resp = dispatch_preview_request(&cfg, &routes, &rewritten, false);
                        let _ = resp.write_to(&mut stream, false);
                        continue;
                    }
                    crate::api::MiddlewareOutcome::Response(out) => {
                        let resp = dev::api_outcome_response(out);
                        let _ = resp.write_to(&mut stream, false);
                        continue;
                    }
                }
            } else if crate::ssr_stream::try_handle_streaming(&mut stream, &cfg, &routes, &req) {
                continue;
            }
        }
        let resp = handle_preview_request(&cfg, &routes, &req);
        let head_only = req.method.eq_ignore_ascii_case("HEAD");
        let _ = resp.write_to(&mut stream, head_only);
    }
    if let Some(mut w) = ai.take() {
        w.shutdown();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_header_parsing() {
        assert_eq!(parse_range("bytes=0-4", 10), Ok((0, 4)));
        assert_eq!(parse_range("bytes=5-", 10), Ok((5, 9)));
        assert_eq!(parse_range("bytes=-4", 10), Ok((6, 9)));
        assert_eq!(parse_range("bytes=9-100", 10), Ok((9, 9)));
        assert!(parse_range("bytes=10-", 10).is_err());
        assert!(parse_range("bytes=-0", 10).is_err());
        assert!(parse_range("items=0-1", 10).is_err());
        assert!(parse_range("bytes=8-2", 10).is_err());
    }
}
