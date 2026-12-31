// Pure URL, SSRF, redirect-resolution, and pin-formatting helpers extracted
// from `rt/http_client.rs` (H4). Zero QuickJS, libuv, curl, or `unsafe`.

/// Entry-level URL guard: loopback, RFC 1918 private subnets, and cloud-metadata
/// IPs are refused by default unless loopback is allowed explicitly.
pub(super) fn ssrf_url_reject(url: &str, policy_loop_ok: bool) -> Option<&'static str> {
    /* JR-092 (AUDIT-2026-11-08): a set-but-false switch (SOFUU_ALLOW_LOOPBACK=0)
     * used to switch the guard OFF; only a truthy value may. */
    if crate::rt::policy::env_truthy("SOFUU_WEB_ALLOW_INTERNAL") {
        return None;
    }
    /* SOFUU_ALLOW_LOOPBACK=1 permits LOOPBACK only; the metadata endpoint and
     * private ranges stay refused (JR-090/JR-092). */
    let loop_ok = policy_loop_ok || crate::rt::policy::env_truthy("SOFUU_ALLOW_LOOPBACK");
    if let Some((_scheme, authority, _path)) = url_parts(url) {
        let host = authority.rsplit('@').next().unwrap_or(authority);
        /* JR-092: [::1] used to fall through — splitting an authority on the
         * first colon turns "[::1]:8080" into "[", which parses as nothing.
         * A bracketed host is parsed between the brackets instead. */
        let host_no_port = if let Some(rest) = host.strip_prefix('[') {
            match rest.find(']') {
                Some(end) => &rest[..end],
                None => rest,
            }
        } else {
            host.split(':').next().unwrap_or(host)
        };
        if host_no_port.eq_ignore_ascii_case("localhost") || host_no_port.ends_with(".localhost") {
            if loop_ok {
                return None;
            }
            return Some("fetch blocked: loopback host refused (localhost) — set SOFUU_ALLOW_LOOPBACK=1 to permit it");
        }
        if let Ok(ip) = host_no_port.parse::<std::net::IpAddr>() {
            if let Some(class) = crate::rt::policy::ip_internal_class(ip) {
                if class == "loopback" && loop_ok {
                    return None;
                }
                /* JR-090: the refusal names the class it refused, so a
                 * loopback dev server is not reported as a metadata IP. */
                return Some(match class {
                    "cloud metadata" => "fetch blocked: cloud metadata address refused (169.254.169.254)",
                    "loopback" => "fetch blocked: loopback address refused — set SOFUU_ALLOW_LOOPBACK=1 to permit it",
                    "private" => "fetch blocked: private network address refused (RFC 1918)",
                    "CGNAT" => "fetch blocked: CGNAT address refused (100.64.0.0/10)",
                    "link-local" => "fetch blocked: link-local address refused",
                    "unique-local" => "fetch blocked: unique-local IPv6 address refused (fc00::/7)",
                    "unspecified" => "fetch blocked: unspecified address refused",
                    "broadcast" => "fetch blocked: broadcast address refused",
                    _ => "fetch blocked: internal network address refused",
                });
            }
        }
    }
    None
}

/// fetch only speaks http(s) (web.js's own guard mirrors this).
pub(super) fn scheme_ok(url: &str) -> bool {
    let low = url.to_ascii_lowercase();
    low.starts_with("http://") || low.starts_with("https://")
}

/// (scheme, authority, path+query without fragment) for an http(s) URL.
/// None when the URL has no scheme, a non-http scheme, or an empty
/// authority (e.g. `http:///x`).
pub(super) fn url_parts(url: &str) -> Option<(&str, &str, &str)> {
    let (s, rest) = url.split_once("://")?;
    let sl = s.to_ascii_lowercase();
    if sl != "http" && sl != "https" {
        return None;
    }
    let no_frag = rest.split('#').next().unwrap_or(rest);
    match no_frag.find('/') {
        Some(i) => Some((s, &no_frag[..i], &no_frag[i..])),
        None => Some((s, no_frag, "/")),
    }
}

/// scheme://authority (lowercased, scheme included so an https→http
/// downgrade also counts as an origin change). None when the URL does not
/// parse to a non-empty authority. Over-matching (case differences) errs
/// safe: credentials get stripped one hop early.
pub(super) fn origin_of(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let low = scheme.to_ascii_lowercase();
    if low != "http" && low != "https" {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return None;
    }
    Some(format!("{}://{}", low, authority.to_ascii_lowercase()))
}

/// RFC 3986 §5.2.4 remove_dot_segments over a URL path.
pub(super) fn remove_dot_segments(path: &str) -> String {
    let mut segs: Vec<&str> = Vec::new();
    let mut trailing = false;
    for seg in path.split('/').skip(1) {
        match seg {
            "" | "." => trailing = true,
            ".." => {
                segs.pop();
                trailing = true;
            }
            s => {
                segs.push(s);
                trailing = false;
            }
        }
    }
    let mut out = String::new();
    for s in &segs {
        out.push('/');
        out.push_str(s);
    }
    if trailing && !out.ends_with('/') {
        out.push('/');
    }
    if out.is_empty() {
        out.push('/');
    }
    out
}

/// Resolve a Location value against the current URL (RFC 3986 §5, relative
/// reference rules). Absolute non-http(s) targets → None (net-4: no ftp://
/// or file:// redirect targets). Dot segments are normalized in the result.
pub(super) fn resolve_location(cur: &str, loc_raw: &str) -> Option<String> {
    let loc = loc_raw.trim();
    let loc = loc.split('#').next().unwrap_or("");
    if loc.is_empty() {
        return None;
    }
    /* Absolute URI? ':' before any '/'. Non-http(s) absolute targets are
     * refused — anything with a scheme that is not http(s) never resolves. */
    let is_absolute = matches!(
        loc.char_indices().find(|&(_, c)| c == ':' || c == '/'),
        Some((_, ':'))
    );
    if is_absolute && !(loc.starts_with("http://") || loc.starts_with("https://")) {
        return None;
    }
    let (scheme, auth, cur_path) = url_parts(cur)?;
    let path_only = cur_path.split('?').next().unwrap_or("/");
    let merged: String = if is_absolute {
        loc.to_string()
    } else if let Some(rest) = loc.strip_prefix("//") {
        format!("{}://{}", scheme, rest)
    } else if loc.starts_with('/') {
        format!("{}://{}{}", scheme, auth, loc)
    } else if loc.starts_with('?') {
        format!("{}://{}{}{}", scheme, auth, path_only, loc)
    } else {
        let dir = match path_only.rfind('/') {
            Some(i) => &path_only[..=i],
            None => "/",
        };
        format!("{}://{}{}{}", scheme, auth, dir, loc)
    };
    /* Normalize dot segments in the final path (and only the path). */
    let (s2, a2, p2) = url_parts(&merged)?;
    if a2.is_empty() {
        return None;
    }
    let (path, query) = match p2.find('?') {
        Some(i) => (&p2[..i], &p2[i..]),
        None => (p2, ""),
    };
    Some(format!("{}://{}{}{}", s2, a2, remove_dot_segments(path), query))
}

/// Pull the Location header value out of a raw header block
/// (case-insensitive name match, first match wins, CR/LF trimmed).
pub(super) fn extract_location(headers: &[u8]) -> Option<String> {
    for line in headers.split(|&b| b == b'\n') {
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if line.len() >= 9 && line[..9].eq_ignore_ascii_case(b"location:") {
            return Some(String::from_utf8_lossy(&line[9..]).trim().to_string());
        }
    }
    None
}

/// Split an http(s) URL authority into (host, port). Bracketed IPv6 literals
/// are accepted; credentials stay out of the returned host.
pub(super) fn host_and_port(url: &str) -> Option<(String, u16)> {
    let (scheme, authority, _path) = url_parts(url)?;
    let hostport = authority.rsplit('@').next().unwrap_or(authority);
    let default = if scheme.eq_ignore_ascii_case("https") { 443 } else { 80 };
    if let Some(rest) = hostport.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        let tail = &rest[end + 1..];
        let port = tail
            .strip_prefix(':')
            .map(|p| p.parse::<u16>().ok())
            .unwrap_or(Some(default))?;
        return Some((host.to_ascii_lowercase(), port));
    }
    match hostport.rsplit_once(':') {
        Some((h, p)) if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => {
            Some((h.to_ascii_lowercase(), p.parse::<u16>().ok()?))
        }
        _ => Some((hostport.to_ascii_lowercase(), default)),
    }
}

pub(super) fn pin_entry(host: &str, port: u16, ip: std::net::IpAddr) -> String {
    match ip {
        std::net::IpAddr::V6(v6) => format!("{host}:{port}:[{v6}]"),
        std::net::IpAddr::V4(v4) => format!("{host}:{port}:{v4}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_helpers_handle_origins_dots_and_redirects() {
        assert!(scheme_ok("https://example.com"));
        assert!(!scheme_ok("file:///etc/passwd"));
        assert_eq!(origin_of("HTTPS://Example.COM:8443/a").as_deref(), Some("https://example.com:8443"));
        assert_eq!(remove_dot_segments("/a/b/../c/./d"), "/a/c/d");
        assert_eq!(
            resolve_location("https://example.com/a/b", "../c?x=1").as_deref(),
            Some("https://example.com/c?x=1")
        );
        assert!(resolve_location("https://example.com/a", "ftp://evil/x").is_none());
        assert_eq!(
            extract_location(b"HTTP/1.1 302\r\nLocation: /next \r\n").as_deref(),
            Some("/next")
        );
        assert_eq!(host_and_port("http://[::1]:8080/x"), Some(("::1".into(), 8080)));
    }
}
