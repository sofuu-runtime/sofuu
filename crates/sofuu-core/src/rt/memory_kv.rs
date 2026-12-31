// Extracted from rt/memory.rs (H4): KV page store (included inside `impl_qtsq`).

/* ══════════════════════════════════════════════════════════════
 * KV page store (port of src/memory/mod_kv.c)
 * ══════════════════════════════════════════════════════════════ */

struct PageSummary {
    page_id: u32,
    k_summary: [f32; KV_SUMMARY_DIM],
    strength: f32,
    created_at: u32,
}

impl Default for PageSummary {
    fn default() -> Self {
        Self {
            page_id: 0,
            k_summary: [0.0; KV_SUMMARY_DIM],
            strength: 0.0,
            created_at: 0,
        }
    }
}

/// An active decompressed page held in RAM (qtsq_decompress_tensor
/// output, kept whole). We hold at most `max_active` of these.
/// (The tensor fields mirror the C's active_kv_page_t: the C only ever
/// freed them — the resident data itself had no consumer yet either.
/// #[allow(dead_code)] keeps the mirror faithful without lint noise.)
#[allow(dead_code)]
struct ActivePage {
    page_id: u32,
    k: Vec<f32>,
    v: Vec<f32>,
    n_layers: usize,
    n_tokens: usize,
    last_accessed: u32, /* for LRU eviction */
}

struct Kvs {
    file_path: String,
    n_layers: usize,
    n_heads: usize,
    head_dim: usize,
    /* Memory capacities / limits (max_size_gb mirrors the C field — the
     * C also stored it without ever reading it back) */
    #[allow(dead_code)]
    max_size_gb: usize,
    k_precision: qtsq::QtsqTensorPrecision,
    v_precision: qtsq::QtsqTensorPrecision,
    /* In-memory index of all pages (very fast to search) */
    pages: Vec<PageSummary>,
    /* In-memory LRU cache of decompressed tensors */
    active: Vec<ActivePage>,
    max_active: usize,
    access_counter: u32,
    ctx: *mut JSContext,
}

static KV_CLASS_ID: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn kv_finalizer(_rt: *mut qjs::JSRuntime, val: JSValue) {
    let kv = qjs::JS_GetOpaque(val, KV_CLASS_ID.load(Ordering::Relaxed)) as *mut Kvs;
    if kv.is_null() {
        return;
    }
    /* Do NOT call kv_store_close here: it runs kv_flush, which builds JS
     * objects via kv->ctx — ctx may already be freed when a GC finalizer
     * runs (the exact use-after-free cma_finalizer documents and avoids).
     * Free only Rust resources; JS code must flush() explicitly. */
    drop(Box::from_raw(kv));
}

const KV_CLASS_DEF: qjs::JSClassDef = qjs::JSClassDef {
    class_name: c"KVStore".as_ptr(),
    finalizer: Some(kv_finalizer),
    gc_mark: ptr::null_mut(),
    call: ptr::null_mut(),
    exotic: ptr::null_mut(),
};

fn ensure_dir(path: &str) -> Result<(), String> {
    if std::fs::metadata(path).is_err() {
        /* C2: create_dir (single level) silently failed for a nested
         * store path whose parent did not exist yet — every page save
         * then failed with no directory to write into, and the old
         * kv_flush reported success anyway. create_dir_all matches what
         * the brain path already does. A directory that cannot be
         * created is reported: an open that could never write must not
         * look like an empty store. */
        std::fs::create_dir_all(path).map_err(|e| {
            format!("[sofuu/kv] cannot create the store directory {path}: {e}")
        })?;
    }
    Ok(())
}

fn now_u32() -> u32 {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    (secs & 0xFFFF_FFFF) as u32
}

/// evict_lru_page — drop the least-recently-accessed active page
/// (excluding `exclude`), shifting the array down (C semantics).
fn evict_lru_page(kv: &mut Kvs, exclude: Option<usize>) {
    if kv.active.is_empty() {
        return;
    }
    let mut oldest_acc: u32 = u32::MAX;
    let mut oldest_idx: Option<usize> = None;
    for (i, page) in kv.active.iter().enumerate() {
        if exclude == Some(i) {
            continue;
        }
        if page.last_accessed < oldest_acc {
            oldest_acc = page.last_accessed;
            oldest_idx = Some(i);
        }
    }
    if let Some(idx) = oldest_idx {
        kv.active.remove(idx);
    }
}

/// Mean-pool the page's K tensor across (layers, heads, tokens) into a
/// fixed-dim summary vector (the index's cosine-search signature).
/// The K layout is [layer][head][token][head_dim], and the pooled vector
/// always ends up L2-normalized so kv_search's cosine is well-defined.
fn compute_k_summary(
    p: &mut PageSummary,
    k: &[f32],
    n_layers: usize,
    n_heads: usize,
    n_tokens: usize,
    head_dim: usize,
) {
    p.k_summary.fill(0.0);
    if k.is_empty() {
        return;
    }

    if n_tokens == 0 {
        p.k_summary[0] = 1.0; /* unit vector on zero length (norm stays valid) */
        return;
    }

    /* Mean-pool across COMPONENTS: the K layout is
     * [layer][head][token][head_dim]; each page's summary is the
     * average of all its head_dim-wide slices, so the index signature
     * is a distributed vector (matches the C-era index.json files).
     * (The first port pooled into a single slot (t % 64) which made
     * every summary degenerate to [1,0,0,...] after normalization —
     * all pages tied at rank 1.) */
    let pool = (n_layers.wrapping_mul(n_heads).wrapping_mul(n_tokens)).max(1);
    let mut sums = [0.0f32; KV_SUMMARY_DIM];
    let stride = head_dim.max(1);
    for l in 0..n_layers {
        for h in 0..n_heads {
            for t in 0..n_tokens {
                let base = ((l * n_heads + h) * n_tokens + t) * stride;
                if base + head_dim > k.len() {
                    continue; /* defensive — C read OOB here */
                }
                for j in 0..head_dim {
                    let slot = j % KV_SUMMARY_DIM;
                    sums[slot] += k[base + j] / pool as f32;
                }
            }
        }
    }
    for (dst, src) in p.k_summary.iter_mut().zip(sums.iter()) {
        *dst = *src;
    }

    /* Normalize the pooled vector (guards empty pages + zero-norm
     * degenerates) */
    let mut norm = 0.0f32;
    for i in 0..KV_SUMMARY_DIM {
        norm += p.k_summary[i] * p.k_summary[i];
    }
    if norm > 0.0 {
        let inv = 1.0f32 / norm.sqrt();
        for v in p.k_summary.iter_mut() {
            *v *= inv;
        }
    } else {
        p.k_summary[0] = 1.0;
    }
}

/// Serialize one page's k_summary as a JSON float array using C `%g`
/// formatting (via snprintf) so index.json stays byte-identical to the
/// files the retired C kv_flush wrote.
fn json_floats(vals: &[f32]) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(vals.len() * 16 + 8);
    out.push(b'[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        let mut buf = [0u8; 64];
        // SAFETY: snprintf writes at most 63 bytes + NUL into buf.
        let n = unsafe {
            libc::snprintf(
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                c"%g".as_ptr(),
                *v as f64,
            )
        };
        if n <= 0 {
            return None;
        }
        out.extend_from_slice(&buf[..n as usize]);
    }
    out.push(b']');
    Some(out)
}

/// Parse a JSON float array (from the persisted index) back into `out`.
/// Returns 0 on success, -1 when missing/malformed (C parse_float_array).
unsafe fn parse_float_array(
    ctx: *mut JSContext,
    item: JSValueConst,
    key: &CStr,
    out: &mut [f32],
) -> c_int {
    let arr = qjs::sofuu_js_get_property_str(ctx, item, key.as_ptr());
    if qjs::JS_IsArray(ctx, arr) == 0 {
        qjs::sofuu_js_free_value(ctx, arr);
        return -1;
    }
    let mut len: u32 = 0;
    let lv = qjs::sofuu_js_get_property_str(ctx, arr, c"length".as_ptr());
    qjs::sofuu_js_to_uint32(ctx, &mut len, lv);
    qjs::sofuu_js_free_value(ctx, lv);
    let take = (len as usize).min(out.len());
    for i in 0..take {
        let el = qjs::JS_GetPropertyUint32(ctx, arr, i as u32);
        let mut d: f64 = 0.0;
        qjs::JS_ToFloat64(ctx, &mut d, el);
        out[i] = d as f32;
        qjs::sofuu_js_free_value(ctx, el);
    }
    if take < out.len() {
        out[take..].fill(0.0);
    }
    qjs::sofuu_js_free_value(ctx, arr);
    0
}

/// kv_store_open — load the index if it exists (JS-parsed, exactly like
/// the C), else start with an empty summary index.
///
/// A store that cannot be opened is an ERROR carrying the reason, never
/// an empty store: a caller that cannot reach its store must not be told
/// that the store holds nothing.
unsafe fn kv_store_open(
    ctx: *mut JSContext,
    path: &str,
    n_layers: usize,
    n_heads: usize,
    head_dim: usize,
) -> Result<Box<Kvs>, String> {
    /* A store directory that cannot be created is a refusal, not an
     * empty store: every later write would fail, and answering "no
     * pages" would hide that. */
    if let Err(e) = ensure_dir(path) {
        eprintln!("{e}");
        return Err(e);
    }
    // P3 (AUDIT-2026-09-07): crashed kv writers left `page_NNNN.qtsq.tmp`
    // siblings behind forever — sweep them once per open (age-guarded).
    sweep_stale_tmp_dir(path);
    /* C2: replay a crashed commit (page or index) before reading the
     * index, so the store opens on the newest committed state. */
    let recovery = crate::rt::wal::recover(path);
    if recovery.journal_found {
        eprintln!(
            "[sofuu/kv] recovered interrupted commit ({} rolled forward, {} rolled back)",
            recovery.rolled_forward, recovery.rolled_back
        );
    }

    let mut kv = Box::new(Kvs {
        file_path: path.to_string(),
        n_layers,
        n_heads,
        head_dim,
        max_size_gb: 256,
        k_precision: qtsq::QTSQ_TENSOR_F8,
        v_precision: qtsq::QTSQ_TENSOR_F16,
        pages: Vec::new(),
        active: Vec::new(),
        max_active: 2, /* Extremely strict by default: hold at most 2 decompressed pages to protect RAM */
        access_counter: 1,
        ctx,
    });

    let idx_path = format!("{}/index.json", path);
    let mut index_parsed = false;
    /* An index that EXISTS but cannot be read is a store failure, not a
     * store without pages: answering "no pages" for an unreadable
     * index would orphan every page that is on disk. */
    let index_bytes = match std::fs::read(&idx_path) {
        Ok(data) => Some(data),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            let reason = format!("cannot read the store index {idx_path}: {e}");
            eprintln!("[sofuu/kv] {reason}");
            return Err(reason);
        }
    };
    if let Some(data) = index_bytes {
        if !data.is_empty() {
            let mut json_buf = data.to_vec();
            json_buf.push(0);
            let meta_obj = qjs::JS_ParseJSON(
                ctx,
                json_buf.as_ptr() as *const c_char,
                data.len(),
                c"index.json".as_ptr(),
            );
            if !qjs::is_exception(meta_obj) {
                let pages_arr = qjs::sofuu_js_get_property_str(ctx, meta_obj, c"pages".as_ptr());
                if qjs::JS_IsArray(ctx, pages_arr) != 0 {
                    let mut arr_len: u32 = 0;
                    let len_val = qjs::sofuu_js_get_property_str(ctx, pages_arr, c"length".as_ptr());
                    qjs::sofuu_js_to_uint32(ctx, &mut arr_len, len_val);
                    qjs::sofuu_js_free_value(ctx, len_val);

                    /* ml-1 (AUDIT-2026-09-07): arr_len is the parsed
                     * array's real length (JS_IsArray-gated), so the
                     * loop below is item-bounded — but clamp the upfront
                     * reservation so a giant-but-well-formed index (or a
                     * future parser change) cannot turn reserve() into
                     * the amplifier. Vec growth covers the true count. */
                    const KV_PAGES_RESERVE_CAP: u32 = 1 << 16;
                    kv.pages.reserve(arr_len.min(KV_PAGES_RESERVE_CAP) as usize + 256);

                    for i in 0..arr_len {
                        let item = qjs::JS_GetPropertyUint32(ctx, pages_arr, i);
                        let mut p = PageSummary::default();

                        let v_id = qjs::sofuu_js_get_property_str(ctx, item, c"page_id".as_ptr());
                        qjs::sofuu_js_to_uint32(ctx, &mut p.page_id, v_id);
                        qjs::sofuu_js_free_value(ctx, v_id);

                        let v_str = qjs::sofuu_js_get_property_str(ctx, item, c"strength".as_ptr());
                        let mut st: f64 = 1.0;
                        qjs::JS_ToFloat64(ctx, &mut st, v_str);
                        p.strength = st as f32;
                        qjs::sofuu_js_free_value(ctx, v_str);

                        let v_time = qjs::sofuu_js_get_property_str(ctx, item, c"created_at".as_ptr());
                        qjs::sofuu_js_to_uint32(ctx, &mut p.created_at, v_time);
                        qjs::sofuu_js_free_value(ctx, v_time);

                        /* Restore the persisted 64-dim K summary. Older
                         * index files (or a zeroed entry) leave it
                         * zeroed, exactly as before — such pages just
                         * rank as neutral. */
                        if parse_float_array(ctx, item, c"k_summary", &mut p.k_summary) != 0 {
                            p.k_summary.fill(0.0);
                        }

                        qjs::sofuu_js_free_value(ctx, item);
                        kv.pages.push(p);
                    }
                }
                qjs::sofuu_js_free_value(ctx, pages_arr);
                index_parsed = true;
            } else {
                /* C2: a corrupt index used to read as "no pages" — the
                 * whole store silently disappeared. Say so; the orphan
                 * adoption below then re-links the pages that are still
                 * on disk. */
                eprintln!(
                    "[sofuu/kv] index.json is unreadable ({} bytes) — adopting pages from disk",
                    data.len()
                );
            }
            qjs::sofuu_js_free_value(ctx, meta_obj);
        }
    }
    /* C2: a crash between a page write and the index flush leaves the
     * page on disk but absent from the index — invisible forever. Adopt
     * every page file the index does not know about; they rank neutral
     * (zeroed k_summary) until the next flush records them. */
    let mut adopted = 0usize;
    let entries = match std::fs::read_dir(path) {
        Ok(entries) => entries,
        Err(e) => {
            let reason = format!("cannot list the store directory {path}: {e}");
            eprintln!("[sofuu/kv] {reason}");
            return Err(reason);
        }
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix("page_") else { continue };
        let Some(id_str) = rest.strip_suffix(".qtsq") else { continue };
        let Ok(page_id) = id_str.parse::<u32>() else { continue };
        if page_id == 0 || kv.pages.iter().any(|p| p.page_id == page_id) {
            continue;
        }
        kv.pages.push(PageSummary {
            page_id,
            strength: 0.0,
            created_at: 0,
            k_summary: [0.0; KV_SUMMARY_DIM],
        });
        adopted += 1;
    }
    if adopted > 0 {
        kv.pages.sort_by_key(|p| p.page_id);
        eprintln!(
            "[sofuu/kv] adopted {adopted} page(s) missing from the index{}",
            if index_parsed { "" } else { " (index was unreadable)" }
        );
    }
    Ok(kv)
}

/// kv_page_save — compress and append a page; updates index K-summary.
/// Returns the new page id (0 on failure).
unsafe fn kv_page_save(kv: &mut Kvs, k: &[f32], v: &[f32], n_tokens: usize, strength: f32) -> u32 {
    let count = kv
        .n_layers
        .wrapping_mul(kv.n_heads)
        .wrapping_mul(n_tokens)
        .wrapping_mul(kv.head_dim);
    /* The C memcpy'd `count` floats from the caller's buffers without
     * checking their length — refuse short arrays (OOB-read fix). */
    if k.len() < count || v.len() < count {
        return 0;
    }

    let new_id = kv.pages.len() as u32 + 1;
    let page_path = format!("{}/page_{:08}.qtsq", kv.file_path, new_id);

    /* Create a mini container just for this single KV page to keep file
     * sizes small and GC easy. C ignored qtsq_init/container_create rc —
     * a failure surfaces via the save step below, same net result. */
    let container = qtsq::qtsq_ctx_alloc();
    if container.is_null() {
        return 0;
    }
    qtsq::qtsq_init(container);
    let _ = qtsq::qtsq_container_create(container);
    /* Phase 7: qtc write codec — see cma_qtsq_save's comment. */
    unsafe { (*container).set_codec(qtsq::QTSQ_CODEC_QTC) };

    let mut r = kv_qtsq_save_page(
        container,
        k.as_ptr(),
        v.as_ptr(),
        kv.n_layers,
        kv.n_heads,
        n_tokens,
        kv.head_dim,
        new_id,
        kv.k_precision,
        kv.v_precision,
    );
    if r == QTSQ_OK {
        r = kv_qtsq_flush(container, &page_path);
    }
    qtsq::qtsq_free(container);
    qtsq::qtsq_ctx_free(container);

    if r != QTSQ_OK {
        // P3 (AUDIT-2026-09-07): a failed flush can leave a partial
        // page_{id}.qtsq behind. The next save reuses this id (pages.len()
        // never advanced) and would overwrite it, but until then the file
        // on disk is a corrupt page for anything that reads by path —
        // remove it so disk never disagrees with the in-memory index.
        let _ = std::fs::remove_file(&page_path);
        return 0;
    }

    let mut p = PageSummary {
        page_id: new_id,
        strength,
        created_at: now_u32(),
        k_summary: [0.0; KV_SUMMARY_DIM],
    };
    compute_k_summary(&mut p, k, kv.n_layers, kv.n_heads, n_tokens, kv.head_dim);
    kv.pages.push(p);

    /* Also load it into RAM cache immediately since it was just generated */
    if kv.active.len() >= kv.max_active {
        evict_lru_page(kv, None);
    }
    kv.active.push(ActivePage {
        page_id: new_id,
        k: k[..count].to_vec(),
        v: v[..count].to_vec(),
        n_layers: kv.n_layers,
        n_tokens,
        last_accessed: kv.access_counter,
    });
    kv.access_counter = kv.access_counter.wrapping_add(1);

    new_id
}

/// kv_get_page — find in the LRU cache, else load from SSD. Returns
/// true when the page is (now) resident.
unsafe fn kv_get_page(kv: &mut Kvs, page_id: u32) -> bool {
    if page_id == 0 {
        return false;
    }

    /* Check cache */
    for page in kv.active.iter_mut() {
        if page.page_id == page_id {
            page.last_accessed = kv.access_counter;
            kv.access_counter = kv.access_counter.wrapping_add(1);
            return true;
        }
    }

    /* Load from SSD */
    let page_path = format!("{}/page_{:08}.qtsq", kv.file_path, page_id);
    let Ok((k, v, l, tok)) = kv_qtsq_load_page(&page_path, page_id) else {
        return false; /* Error or page missing */
    };

    if kv.active.len() >= kv.max_active {
        evict_lru_page(kv, None);
    }
    kv.active.push(ActivePage {
        page_id,
        k,
        v,
        n_layers: l,
        n_tokens: tok,
        last_accessed: kv.access_counter,
    });
    kv.access_counter = kv.access_counter.wrapping_add(1);

    true
}

/// kv_search — naive linear scan over the small summary index (64-float
/// signatures, thousands scanned in <1ms with the SIMD cosine kernel).
fn kv_search(kv: &mut Kvs, query_summary_64: &[f32], n_hints: usize) -> Vec<u32> {
    if kv.pages.is_empty() || query_summary_64.len() < KV_SUMMARY_DIM || n_hints == 0 {
        return Vec::new();
    }

    let mut matches: Vec<(u32, f32)> = Vec::with_capacity(kv.pages.len());
    for p in &kv.pages {
        // SAFETY: the SIMD kernel reads exactly 64 floats from both sides.
        let mut sim = unsafe { sofuu_cosine_f32(query_summary_64.as_ptr(), p.k_summary.as_ptr(), KV_SUMMARY_DIM) };
        /* Apply decay/strength weighting */
        sim *= p.strength;
        matches.push((p.page_id, sim));
    }

    /* Sort matches, simplest way for small counts is insertion for top N */
    let mut top_ids: Vec<u32> = Vec::with_capacity(n_hints);
    for _k in 0..n_hints.min(kv.pages.len()) {
        let mut best_sim: f32 = -2.0;
        let mut best_idx: usize = 0;
        for (i, m) in matches.iter().enumerate() {
            if m.1 > best_sim {
                best_sim = m.1;
                best_idx = i;
            }
        }
        if best_sim == -2.0 {
            break;
        }
        top_ids.push(matches[best_idx].0);
        matches[best_idx].1 = -3.0; /* Exclude from next pass */
    }
    top_ids
}

/// kv_flush — write the summary index to index.json (JS-stringified,
/// same object shape + %g numbers as the C).
unsafe fn kv_flush(kv: &mut Kvs) -> c_int {
    let idx_path = format!("{}/index.json", kv.file_path);

    let root = qjs::sofuu_js_new_object(kv.ctx);
    let arr = qjs::JS_NewArray(kv.ctx);

    for (i, p) in kv.pages.iter().enumerate() {
        let item = qjs::sofuu_js_new_object(kv.ctx);
        qjs::sofuu_js_set_property_str(
            kv.ctx,
            item,
            c"page_id".as_ptr(),
            qjs::sofuu_js_new_uint32(kv.ctx, p.page_id),
        );
        qjs::sofuu_js_set_property_str(
            kv.ctx,
            item,
            c"strength".as_ptr(),
            qjs::sofuu_js_new_float64(kv.ctx, p.strength as f64),
        );
        qjs::sofuu_js_set_property_str(
            kv.ctx,
            item,
            c"created_at".as_ptr(),
            qjs::sofuu_js_new_uint32(kv.ctx, p.created_at),
        );
        if let Some(j) = json_floats(&p.k_summary) {
            let cj = CString::new(j).unwrap_or_default();
            let jv = qjs::JS_ParseJSON(kv.ctx, cj.as_ptr(), cj.as_bytes().len(), c"<k_summary>".as_ptr());
            if !qjs::is_exception(jv) {
                qjs::sofuu_js_set_property_str(kv.ctx, item, c"k_summary".as_ptr(), jv);
            } else {
                qjs::sofuu_js_get_exception(kv.ctx); /* clear; persist page without summary */
                qjs::sofuu_js_free_value(kv.ctx, jv);
            }
        }
        qjs::JS_SetPropertyUint32(kv.ctx, arr, i as u32, item);
    }
    qjs::sofuu_js_set_property_str(kv.ctx, root, c"pages".as_ptr(), arr);

    let str_val = qjs::JS_JSONStringify(kv.ctx, root, qjs::sofuu_js_undefined(), qjs::sofuu_js_undefined());
    let json_c = qjs::sofuu_js_to_cstring(kv.ctx, str_val);
    if json_c.is_null() {
        /* Stringify threw — free what we hold and report failure instead
         * of writing nothing (mirrors the C null-check). */
        qjs::sofuu_js_free_value(kv.ctx, str_val);
        qjs::sofuu_js_free_value(kv.ctx, root);
        return -1;
    }

    let bytes = CStr::from_ptr(json_c).to_bytes();
    /* C2: the index is the commit record for every page on disk — a bare
     * fs::write here meant a crash mid-write left a truncated index.json
     * that kv_store_open silently read as "no pages", orphaning the whole
     * store. Stage + journal + durable publish, exactly like a page. */
    let tmp_path = format!("{idx_path}.tmp");
    let wrote = std::fs::write(&tmp_path, bytes).is_ok();
    let mut journal = crate::rt::wal::Journal::begin(&kv.file_path);
    let recorded = journal
        .as_mut()
        .map(|j| j.record(&tmp_path, &idx_path))
        .unwrap_or(false);
    let published = wrote && crate::rt::wal::publish(&tmp_path, &idx_path);
    /* The journal we own must not outlive this attempt. A journal that
     * stays behind describes a commit that is no longer pending: the
     * rename either landed (so the intent is spent) or the staged bytes
     * are discarded (so the intent is void). Either way the next writer
     * in this directory would have to wait for it to age out. */
    if let Some(j) = journal {
        if published && recorded {
            j.commit();
        } else {
            j.abandon();
        }
    }
    if !published {
        let _ = std::fs::remove_file(&tmp_path);
    }

    qjs::sofuu_js_free_cstring(kv.ctx, json_c);
    qjs::sofuu_js_free_value(kv.ctx, str_val);
    qjs::sofuu_js_free_value(kv.ctx, root);

    if published { 0 } else { -1 }
}

unsafe fn kv_from_this<'a>(ctx: *mut JSContext, this_val: JSValueConst) -> Option<&'a mut Kvs> {
    let p = qjs::JS_GetOpaque2(ctx, this_val, KV_CLASS_ID.load(Ordering::Relaxed)) as *mut Kvs;
    if p.is_null() {
        None
    } else {
        Some(&mut *p)
    }
}

unsafe extern "C" fn js_kv_open(
    ctx: *mut JSContext,
    _this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 {
        return qjs::JS_ThrowTypeError(ctx, c"Expected path and config object".as_ptr());
    }
    let path = qjs::sofuu_js_to_cstring(ctx, *argv);
    let cfg = *argv.add(1);

    let mut n_l: u32 = 0;
    let mut n_h: u32 = 0;
    let mut h_d: u32 = 0;
    let v_nl = qjs::sofuu_js_get_property_str(ctx, cfg, c"nLayers".as_ptr());
    qjs::sofuu_js_to_uint32(ctx, &mut n_l, v_nl);
    qjs::sofuu_js_free_value(ctx, v_nl);
    let v_nh = qjs::sofuu_js_get_property_str(ctx, cfg, c"nHeads".as_ptr());
    qjs::sofuu_js_to_uint32(ctx, &mut n_h, v_nh);
    qjs::sofuu_js_free_value(ctx, v_nh);
    let v_hd = qjs::sofuu_js_get_property_str(ctx, cfg, c"headDim".as_ptr());
    qjs::sofuu_js_to_uint32(ctx, &mut h_d, v_hd);
    qjs::sofuu_js_free_value(ctx, v_hd);

    let kv = match cstr_opt(path).map(|p| kv_store_open(ctx, &p, n_l as usize, n_h as usize, h_d as usize)) {
        Some(Ok(kv)) => Ok(kv),
        Some(Err(reason)) => Err(reason),
        /* A path that is not text names no store: a caller that cannot
         * name its store has not opened an empty one. */
        None => Err("the store path is not text".to_string()),
    };

    if !path.is_null() {
        qjs::sofuu_js_free_cstring(ctx, path);
    }

    let kv = match kv {
        Ok(kv) => kv,
        Err(reason) => {
            /* A store that cannot be opened is a typed refusal carrying
             * the reason, not a bare InternalError that tells the caller
             * nothing about which store failed or why. */
            return throw_coded(ctx, E_STORE, &format!("memory.kv.open: {reason}"));
        }
    };
    let obj = qjs::JS_NewObjectClass(ctx, KV_CLASS_ID.load(Ordering::Relaxed) as c_int);
    if !qjs::is_exception(obj) {
        qjs::JS_SetOpaque(obj, Box::into_raw(kv).cast());
    }
    obj
}

unsafe extern "C" fn js_kv_save(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 3 {
        return qjs::JS_ThrowTypeError(
            ctx,
            c"Expected K(Float32Array), V(Float32Array), n_tokens".as_ptr(),
        );
    }

    /* cma_vector throws the CODED refusal (E_TYPE / E_NONFINITE). */
    let Some(k) = cma_vector(ctx, *argv, false) else {
        return qjs::sofuu_js_exception();
    };
    let Some(v) = cma_vector(ctx, *argv.add(1), false) else {
        return qjs::sofuu_js_exception();
    };

    let mut n_tok: u32 = 0;
    if qjs::sofuu_js_to_uint32(ctx, &mut n_tok, *argv.add(2)) != 0 {
        return qjs::sofuu_js_exception();
    }
    let Some(kv) = kv_from_this(ctx, this_val) else {
        return qjs::sofuu_js_exception();
    };
    let pid = kv_page_save(kv, &k, &v, n_tok as usize, 1.0);
    qjs::sofuu_js_new_uint32(ctx, pid)
}

unsafe extern "C" fn js_kv_search(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 {
        return qjs::JS_ThrowTypeError(
            ctx,
            c"Expected query(Float32Array[64]) and n_hints".as_ptr(),
        );
    }

    let Some(query) = cma_vector(ctx, *argv, false) else {
        return qjs::sofuu_js_exception();
    };

    let mut n_hints: u32 = 0;
    qjs::sofuu_js_to_uint32(ctx, &mut n_hints, *argv.add(1));
    if n_hints > 1024 {
        /* P1-6: same clamp as the CMA hints path — kv_search reserves
         * with_capacity(n_hints), so an unclamped count is a 17GB OOM. */
        n_hints = 1024;
    }

    let Some(kv) = kv_from_this(ctx, this_val) else {
        return qjs::sofuu_js_exception();
    };
    let hints = kv_search(kv, &query, n_hints as usize);

    let arr = qjs::JS_NewArray(ctx);
    for (i, id) in hints.iter().enumerate() {
        qjs::JS_SetPropertyUint32(ctx, arr, i as u32, qjs::sofuu_js_new_uint32(ctx, *id));
    }
    arr
}

unsafe extern "C" fn js_kv_flush(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let Some(kv) = kv_from_this(ctx, this_val) else {
        return qjs::sofuu_js_exception();
    };
    let r = kv_flush(kv);
    qjs::sofuu_js_new_int32(ctx, r)
}

thread_local! {
    static KV_PROTO_FUNCS: [qjs::JSCFunctionListEntry; 3] = [
        cfunc_entry(c"save", 3, js_kv_save),
        cfunc_entry(c"search", 2, js_kv_search),
        cfunc_entry(c"flush", 0, js_kv_flush),
    ];
    static KV_MODULE_FUNCS: [qjs::JSCFunctionListEntry; 1] =
        [cfunc_entry(c"open", 2, js_kv_open)];
}

