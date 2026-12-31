// Extracted from rt/memory.rs (H4): QTSQ adapter (included inside `impl_qtsq`).

/* ══════════════════════════════════════════════════════════════
 * QTSQ adapter (port of src/memory/qtsq_adapter.c)
 * ══════════════════════════════════════════════════════════════ */

unsafe fn qtsq_adapter_encrypt(ctx: *mut QtsqContext) -> c_int {
    let pw = crate::rt::brain_key::SecretCString::new(sofuu_qtsq_password());
    qtsq::qtsq_vault_encrypt_password(ctx, pw.as_ptr())
}

/// Decrypt a context loaded with qtsq_read when its header says encrypted.
/// B4: the machine key first, then the legacy fixed password — returning
/// whether the LEGACY one opened it, so the caller re-encrypts on the
/// next write. Retrying on the same context is safe: the codec verifies
/// the HMAC before touching the ciphertext (qtsq_vault.c).
unsafe fn qtsq_adapter_decrypt_ex(ctx: *mut QtsqContext) -> Result<bool, c_int> {
    if !(*ctx).is_encrypted() {
        return Ok(false);
    }
    let pw = crate::rt::brain_key::SecretCString::new(sofuu_qtsq_password());
    if qtsq::qtsq_vault_decrypt_password(ctx, pw.as_ptr()) == QTSQ_OK {
        return Ok(false);
    }
    let legacy = crate::rt::brain_key::SecretCString::new(SOFUU_QTSQ_LEGACY_PASSWORD.to_string());
    if qtsq::qtsq_vault_decrypt_password(ctx, legacy.as_ptr()) == QTSQ_OK {
        if crate::rt::brain_key::strict_vault_enabled() {
            crate::rt::brain_key::report_strict_vault_refusal();
            return Err(crate::rt::brain_store::ERR_STRICT_VAULT);
        }
        return Ok(true);
    }
    Err(qtsq::QTSQ_ERR_FORMAT)
}

/// The pre-B4 call shape: decrypt, discarding the legacy flag.
unsafe fn qtsq_adapter_decrypt(ctx: *mut QtsqContext) -> c_int {
    match qtsq_adapter_decrypt_ex(ctx) {
        Ok(_) => QTSQ_OK,
        Err(e) => e,
    }
}

/// cma_qtsq_save — write the "memories" f32 tensor + "metadata" JSON
/// streams, then pack → encrypt → fail-closed write.
///
/// Retained as the encrypted default for tests and diagnostic callers;
/// the runtime always picks a mode explicitly (`_mode`), because the
/// handle may have been opened plaintext (Pass 2.2).
#[allow(dead_code)]
unsafe fn cma_qtsq_save(
    path: &str,
    vecs: Option<&[f32]>,
    n_memories: usize,
    vec_dim: usize,
    metadata_json: &str,
) -> c_int {
    cma_qtsq_save_mode(path, vecs, n_memories, vec_dim, metadata_json, false)
}

/// `cma_qtsq_save` with the Stabilization Freeze's zero-KDF mode. The
/// legacy single-file brain path uses this when the handle was opened
/// plaintext, so a store never silently flips back to the vault on its
/// first migration flush.
unsafe fn cma_qtsq_save_mode(
    path: &str,
    vecs: Option<&[f32]>,
    n_memories: usize,
    vec_dim: usize,
    metadata_json: &str,
    plaintext: bool,
) -> c_int {
    let ctmp = CString::new(format!("{path}.tmp")).unwrap_or_default();
    /* The brain lives at <project>/.sofuu/brain/brain.qtsq now — make
     * sure the folder exists before the codec (which does not mkdir)
     * writes the tmp file. */
    if let Some(parent) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let container = qtsq::qtsq_ctx_alloc();
    if container.is_null() {
        return qtsq::QTSQ_ERR_ALLOC;
    }
    let mut r = qtsq::qtsq_container_create(container);
    if r == QTSQ_OK {
        /* Phase 7: every write context rides the qtc compressor — the
         * zlib write path in the current checkout produces containers
         * its own read path cannot parse back (2026-08-30). zlib stays
         * read-only for legacy files. */
        unsafe { (*container).set_codec(qtsq::QTSQ_CODEC_QTC) };
        /* Stream 1: memory vectors (lossless f32, flat table).
         * OMITTED when there is nothing to store: the QTSQ tensor
         * compressor rejects a zero-length payload, so an "empty"
         * stream cannot be written. An empty brain is therefore a
         * valid container with metadata only — the loader recognizes
         * that shape (see cma_open) instead of calling it corrupt. */
        if let Some(vecs) = vecs {
            if !vecs.is_empty() && vec_dim > 0 {
                let sub = qtsq::qtsq_ctx_alloc();
                if sub.is_null() {
                    qtsq::qtsq_free(container);
                    qtsq::qtsq_ctx_free(container);
                    return qtsq::QTSQ_ERR_ALLOC;
                }
                let init_rc = qtsq::qtsq_init(sub);
                if init_rc != QTSQ_OK {
                    qtsq::qtsq_ctx_free(sub);
                    qtsq::qtsq_free(container);
                    qtsq::qtsq_ctx_free(container);
                    return init_rc;
                }
                unsafe { (*sub).set_codec(qtsq::QTSQ_CODEC_QTC) };
                let dims: [u32; 2] = [n_memories as u32, vec_dim as u32];
                r = qtsq::qtsq_compress_tensor(sub, vecs.as_ptr(), n_memories * vec_dim, dims.as_ptr(), 2, QTSQ_LEVEL_FULL);
                if r == QTSQ_OK {
                    r = qtsq::qtsq_container_add_stream(container, sub, c"memories".as_ptr());
                }
                qtsq::qtsq_free(sub);
                qtsq::qtsq_ctx_free(sub);
                if r != QTSQ_OK {
                    qtsq::qtsq_free(container);
                    qtsq::qtsq_ctx_free(container);
                    return r;
                }
            }
        }

        /* Stream 2: metadata JSON */
        if !metadata_json.is_empty() {
            let cmeta = CString::new(metadata_json).unwrap_or_default();
            let sub = qtsq::qtsq_ctx_alloc();
            if sub.is_null() {
                qtsq::qtsq_free(container);
                qtsq::qtsq_ctx_free(container);
                return qtsq::QTSQ_ERR_ALLOC;
            }
            let init_rc = qtsq::qtsq_init(sub);
            if init_rc != QTSQ_OK {
                qtsq::qtsq_ctx_free(sub);
                qtsq::qtsq_free(container);
                qtsq::qtsq_ctx_free(container);
                return init_rc;
            }
            unsafe { (*sub).set_codec(qtsq::QTSQ_CODEC_QTC) };
            r = qtsq::qtsq_compress_json(sub, cmeta.as_ptr(), cmeta.as_bytes().len());
            if r == QTSQ_OK {
                r = qtsq::qtsq_container_add_stream(container, sub, c"metadata".as_ptr());
            }
            qtsq::qtsq_free(sub);
            qtsq::qtsq_ctx_free(sub);
            if r != QTSQ_OK {
                qtsq::qtsq_free(container);
                qtsq::qtsq_ctx_free(container);
                return r;
            }
        }

        /* Pack → encrypt → fail-closed write. Write to a .tmp sibling
         * and atomically rename over the real path so a crash mid-write
         * can never corrupt the existing brain file. */
        if plaintext {
            /* `qtsq_container_pack` installs a security salt, and
             * `qtsq_write_plaintext` then refuses the context with
             * QTSQ_ERR_ENCRYPTED. The codec's plaintext entry point is
             * the streaming pack_write, which requires the unsalted stub
             * this handler still has. */
            r = qtsq::qtsq_container_pack_write(container, ctmp.as_ptr(), 1);
        } else {
            r = qtsq::qtsq_container_pack(container);
            if r == QTSQ_OK {
                r = qtsq_adapter_encrypt(container);
            }
            if r == QTSQ_OK {
                r = qtsq::qtsq_write(container, ctmp.as_ptr());
            }
        }
    }
    qtsq::qtsq_free(container);
    qtsq::qtsq_ctx_free(container);
    if r == QTSQ_OK {
        /* C2: durable atomic publish behind a write-ahead journal.
         * fsync the staged file, record the intent (+digest) and fsync
         * the record, rename, fsync the directory, then clear the
         * journal. A crash at any point is recovered on the next open:
         * roll forward when the staged bytes are intact and match,
         * roll back when they are not — the old brain is never left
         * half-replaced. A journal we cannot claim (a live writer on
         * the same project) degrades to the plain durable publish. */
        let tmp = format!("{path}.tmp");
        let dir = std::path::Path::new(path)
            .parent()
            .map(|d| d.to_string_lossy().to_string())
            .unwrap_or_else(|| ".".to_string());
        let mut journal = crate::rt::wal::Journal::begin(&dir);
        let recorded = journal
            .as_mut()
            .map(|j| j.record(&tmp, path))
            .unwrap_or(false);
        if crate::rt::wal::publish(&tmp, path) {
            if recorded {
                if let Some(j) = journal {
                    j.commit();
                }
            }
        } else {
            let _ = std::fs::remove_file(&tmp);
            r = qtsq::QTSQ_ERR_FORMAT;
        }
    } else {
        let _ = std::fs::remove_file(format!("{path}.tmp"));
    }
    r
}

/// Copy a brain we are about to replace to a backup path that is NEVER
/// clobbered: `<path>.bak`, then `.bak.1`, `.bak.2`, … An earlier
/// fixed-name `.bak` meant every reopen overwrote the only copy of a
/// brain we could not read — the one moment the backup matters most.
fn backup_brain(path: &str) -> String {
    let first = format!("{path}.bak");
    let mut target = first.clone();
    let mut n = 1u32;
    while std::path::Path::new(&target).exists() && n < 1000 {
        target = format!("{path}.bak.{n}");
        n += 1;
    }
    if std::fs::copy(path, &target).is_err() {
        return first;
    }
    target
}

struct BrainData {
    vecs: Vec<f32>,
    n: usize,
    dim: usize,
    meta: Option<String>,
    /// Records already parsed, for the segmented loader: handing these to
    /// hydrate skips the write-to-text/parse-back round trip (470 ms +
    /// 135 ms of a 100k open). `None` means "parse `meta` instead".
    record_values: Option<Vec<serde_json::Value>>,
    found_memories: bool, /* the "memories" stream was present */
    /// B4: the LEGACY fixed password opened this file — the next write
    /// re-encrypts it under the machine key (backup kept first).
    legacy_encryption: bool,
}

/// cma_qtsq_load — read + decrypt a container, extract the "memories"
/// tensor (n/dim from its schema) and the "metadata" JSON stream.
/// The pre-W2 reader: sweeps a crashed writer's staging file, then loads.
unsafe fn cma_qtsq_load(path: &str) -> Result<BrainData, c_int> {
    cma_qtsq_load_opts(path, true)
}

/// `cma_qtsq_load`, without the write when `sweep_tmp` is false — a
/// readonly open (W2.2) may not even delete a stale `{brain}.tmp`.
unsafe fn cma_qtsq_load_opts(path: &str, sweep_tmp: bool) -> Result<BrainData, c_int> {
    // P3 (AUDIT-2026-09-07): every open is the one chance to clear the
    // `{brain}.tmp` a crashed writer left behind (age-guarded — see
    // sweep_stale_tmp_file).
    if sweep_tmp {
        sweep_stale_tmp_file(&format!("{path}.tmp"));
    }
    let cpath = CString::new(path).unwrap_or_default();
    let container = qtsq::qtsq_ctx_alloc();
    if container.is_null() {
        return Err(qtsq::QTSQ_ERR_ALLOC);
    }
    let mut r = qtsq::qtsq_init(container);
    if r == QTSQ_OK {
        r = qtsq::qtsq_read(container, cpath.as_ptr());
    }
    let mut legacy_encryption = false;
    if r == QTSQ_OK {
        match qtsq_adapter_decrypt_ex(container) {
            Ok(l) => legacy_encryption = l,
            Err(e) => r = e,
        }
    }
    if r == QTSQ_OK && (*container).data_type() != qtsq::QTSQ_TYPE_CONTAINER {
        r = qtsq::QTSQ_ERR_TYPE;
    }
    let mut num_streams: u32 = 0;
    if r == QTSQ_OK {
        r = qtsq::qtsq_container_get_count(container, &mut num_streams);
    }

    let mut vecs: Vec<f32> = Vec::new();
    let mut n = 0usize;
    let mut dim = 0usize;
    let mut meta: Option<String> = None;
    let mut found_memories = false;
    let mut i: u32 = 0;
    while i < num_streams && r == QTSQ_OK {
        let sub = qtsq::qtsq_ctx_alloc();
        if sub.is_null() {
            r = qtsq::QTSQ_ERR_ALLOC;
            break;
        }
        let mut name_buf = [0u8; 256];
        r = qtsq::qtsq_container_get_stream(
            container,
            i,
            sub,
            name_buf.as_mut_ptr() as *mut c_char,
            name_buf.len(),
        );
        if r != QTSQ_OK {
            /* The library only qtsq_init()s out_ctx on SUCCESS — freeing
             * an uninitialized context here would free garbage pointers.
             * Drop just the storage block (zeros — safe). */
            qtsq::qtsq_ctx_free(sub);
            break;
        }
        let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char).to_bytes();
        if name == b"memories" && vecs.is_empty() {
            found_memories = true;
            let mut data: *mut f32 = ptr::null_mut();
            let mut count: usize = 0;
            if qtsq::qtsq_decompress_tensor(sub, &mut data, &mut count) == QTSQ_OK {
                /* ml-2 (AUDIT-2026-09-07): the header dims are hostile-
                 * controlled file content — the C compressor validates
                 * neither side. Accept the tensor only when the declared
                 * [n, dim] shape multiplies out to the real float count;
                 * on mismatch skip the stream entirely (vecs stays empty
                 * + n/dim 0 → cma_open falls through to a fresh shell).
                 * The writer always emits [n, dim], so legit files pass. */
                let sd = (*sub).schema_num_dims();
                let shape_ok = if sd >= 2 {
                    ((*sub).schema_dim(0) as usize)
                        .saturating_mul((*sub).schema_dim(1) as usize)
                        == count
                } else {
                    false
                };
                if shape_ok {
                    let slice = std::slice::from_raw_parts(data, count);
                    vecs = slice.to_vec();
                    n = (*sub).schema_dim(0) as usize;
                    dim = (*sub).schema_dim(1) as usize;
                }
                libc::free(data as *mut c_void);
            }
        } else if name == b"metadata" && meta.is_none() {
            let mut raw: *mut u8 = ptr::null_mut();
            let mut raw_size: usize = 0;
            if qtsq::qtsq_decompress_horizon(sub, &mut raw, &mut raw_size) == QTSQ_OK {
                let bytes = std::slice::from_raw_parts(raw, raw_size);
                meta = Some(String::from_utf8_lossy(bytes).into_owned());
                libc::free(raw as *mut c_void);
            }
        }
        qtsq::qtsq_free(sub);
        qtsq::qtsq_ctx_free(sub);
        i += 1;
    }

    qtsq::qtsq_free(container);
    qtsq::qtsq_ctx_free(container);

    if r != QTSQ_OK {
        return Err(r);
    }
    Ok(BrainData {
        vecs,
        n,
        dim,
        meta,
        record_values: None,
        found_memories,
        legacy_encryption,
    })
}

/// kv_qtsq_save_page — quantized K/V tensors as kv_%08u_{K,V} streams.
/// Returns the first failing rc, or QTSQ_OK (=== 0) for count==0 — the
/// C returned bare 0 for an empty page and the caller continued.
#[allow(clippy::too_many_arguments)]
unsafe fn kv_qtsq_save_page(
    container: *mut QtsqContext,
    k: *const f32,
    v: *const f32,
    n_layers: usize,
    n_heads: usize,
    n_tokens: usize,
    head_dim: usize,
    page_id: u32,
    k_precision: qtsq::QtsqTensorPrecision,
    v_precision: qtsq::QtsqTensorPrecision,
) -> c_int {
    if container.is_null() || k.is_null() || v.is_null() {
        return -1;
    }
    let count = n_layers
        .wrapping_mul(n_heads)
        .wrapping_mul(n_tokens)
        .wrapping_mul(head_dim);
    if count == 0 {
        return 0;
    }

    let dims: [u32; 4] = [
        n_layers as u32,
        n_heads as u32,
        n_tokens as u32,
        head_dim as u32,
    ];

    /* 1. K tensor */
    let ctx_k = qtsq::qtsq_ctx_alloc();
    if ctx_k.is_null() {
        return qtsq::QTSQ_ERR_ALLOC;
    }
    qtsq::qtsq_init(ctx_k);
    unsafe { (*ctx_k).set_codec(qtsq::QTSQ_CODEC_QTC) };
    let name_k = format!("kv_{:08}_K", page_id);
    let cname_k = CString::new(name_k).unwrap_or_default();
    let mut r = qtsq::qtsq_compress_tensor_quantized(ctx_k, k, count, dims.as_ptr(), 4, k_precision, QTSQ_LEVEL_FULL);
    if r == QTSQ_OK {
        r = qtsq::qtsq_container_add_stream(container, ctx_k, cname_k.as_ptr());
    }
    qtsq::qtsq_free(ctx_k);
    qtsq::qtsq_ctx_free(ctx_k);
    if r != QTSQ_OK {
        return r;
    }

    /* 2. V tensor */
    let ctx_v = qtsq::qtsq_ctx_alloc();
    if ctx_v.is_null() {
        return qtsq::QTSQ_ERR_ALLOC;
    }
    qtsq::qtsq_init(ctx_v);
    unsafe { (*ctx_v).set_codec(qtsq::QTSQ_CODEC_QTC) };
    let name_v = format!("kv_{:08}_V", page_id);
    let cname_v = CString::new(name_v).unwrap_or_default();
    r = qtsq::qtsq_compress_tensor_quantized(ctx_v, v, count, dims.as_ptr(), 4, v_precision, QTSQ_LEVEL_FULL);
    if r == QTSQ_OK {
        r = qtsq::qtsq_container_add_stream(container, ctx_v, cname_v.as_ptr());
    }
    qtsq::qtsq_free(ctx_v);
    qtsq::qtsq_ctx_free(ctx_v);

    r
}

/// kv_qtsq_load_page — decompress one page's K/V tensors. The K schema
/// is [layers, heads, tokens, dim] — layers/tokens are read from it.
unsafe fn kv_qtsq_load_page(
    kv_file: &str,
    page_id: u32,
) -> Result<(Vec<f32>, Vec<f32>, usize, usize), c_int> {
    let cpath = CString::new(kv_file).unwrap_or_default();
    let container = qtsq::qtsq_ctx_alloc();
    if container.is_null() {
        return Err(qtsq::QTSQ_ERR_ALLOC);
    }
    let mut r = qtsq::qtsq_init(container);
    if r == QTSQ_OK {
        r = qtsq::qtsq_read(container, cpath.as_ptr());
    }
    if r == QTSQ_OK {
        /* V3: files are written encrypted (fail-closed) — decrypt in place. */
        r = qtsq_adapter_decrypt(container);
    }
    let mut num_streams: u32 = 0;
    if r == QTSQ_OK {
        r = qtsq::qtsq_container_get_count(container, &mut num_streams);
    }

    let name_k = format!("kv_{:08}_K", page_id);
    let name_v = format!("kv_{:08}_V", page_id);
    let cname_k = CString::new(name_k).unwrap_or_default();
    let cname_v = CString::new(name_v).unwrap_or_default();

    let mut k_data: Vec<f32> = Vec::new();
    let mut v_data: Vec<f32> = Vec::new();
    let mut n_layers: usize = 0;
    let mut n_tokens: usize = 0;

    if r == QTSQ_OK {
        for i in 0..num_streams {
            let sub = qtsq::qtsq_ctx_alloc();
            if sub.is_null() {
                r = qtsq::QTSQ_ERR_ALLOC;
                break;
            }
            let mut name_buf = [0u8; 256];
            if qtsq::qtsq_container_get_stream(
                container,
                i,
                sub,
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len(),
            ) == QTSQ_OK
            {
                let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char).to_bytes();
                if name == cname_k.as_bytes() {
                    let mut data: *mut f32 = ptr::null_mut();
                    let mut count: usize = 0;
                    if qtsq::qtsq_decompress_tensor(sub, &mut data, &mut count) == QTSQ_OK {
                        /* ml-2 (AUDIT-2026-09-07): the K header is
                         * attacker-controlled in a crafted file — the old
                         * count-parity tail gate accepted hostile dims and
                         * handed them to ActivePage. Require the full
                         * [l, h, tok, d] schema whose saturating product
                         * equals the real float count (the writer always
                         * emits 4-D, so legit pages pass); on mismatch
                         * leave k_data empty — the tail gate then rejects
                         * the page with QTSQ_ERR_FORMAT. */
                        let sd = (*sub).schema_num_dims();
                        let schema_ok = if sd >= 4 {
                            let product = ((*sub).schema_dim(0) as usize)
                                .saturating_mul((*sub).schema_dim(1) as usize)
                                .saturating_mul((*sub).schema_dim(2) as usize)
                                .saturating_mul((*sub).schema_dim(3) as usize);
                            product == count
                        } else {
                            false
                        };
                        if schema_ok {
                            k_data = std::slice::from_raw_parts(data, count).to_vec();
                            n_layers = (*sub).schema_dim(0) as usize;
                            n_tokens = (*sub).schema_dim(2) as usize; /* [l, h, tok, d] */
                        }
                        libc::free(data as *mut c_void);
                    }
                } else if name == cname_v.as_bytes() {
                    let mut data: *mut f32 = ptr::null_mut();
                    let mut count: usize = 0;
                    if qtsq::qtsq_decompress_tensor(sub, &mut data, &mut count) == QTSQ_OK {
                        v_data = std::slice::from_raw_parts(data, count).to_vec();
                        libc::free(data as *mut c_void);
                    }
                }
                qtsq::qtsq_free(sub);
            }
            qtsq::qtsq_ctx_free(sub);
        }
    }

    qtsq::qtsq_free(container);
    qtsq::qtsq_ctx_free(container);

    if r != QTSQ_OK {
        return Err(r);
    }
    if !k_data.is_empty() && !v_data.is_empty() && k_data.len() == v_data.len() {
        return Ok((k_data, v_data, n_layers, n_tokens));
    }
    Err(qtsq::QTSQ_ERR_FORMAT) /* Page not fully found or corrupted */
}

/// kv_qtsq_flush — pack the container (streams → singularity), encrypt
/// (fail-closed gate), then write atomically (tmp + rename).
unsafe fn kv_qtsq_flush(container: *mut QtsqContext, path: &str) -> c_int {
    let ctmp = CString::new(format!("{path}.tmp")).unwrap_or_default();
    let mut r = qtsq::qtsq_container_pack(container);
    if r == QTSQ_OK {
        r = qtsq_adapter_encrypt(container);
    }
    if r == QTSQ_OK {
        r = qtsq::qtsq_write(container, ctmp.as_ptr());
    }
    if r == QTSQ_OK {
        /* C2: same durable publish as the brain — a page that survives
         * a power loss is either the complete new page or the old one,
         * never a torn file. */
        let tmp = format!("{path}.tmp");
        let dir = std::path::Path::new(path)
            .parent()
            .map(|d| d.to_string_lossy().to_string())
            .unwrap_or_else(|| ".".to_string());
        let mut journal = crate::rt::wal::Journal::begin(&dir);
        let recorded = journal
            .as_mut()
            .map(|j| j.record(&tmp, path))
            .unwrap_or(false);
        let published = crate::rt::wal::publish(&tmp, path);
        /* The journal we own must not outlive this attempt: the rename
         * either landed (the intent is spent) or the staged bytes are
         * discarded (the intent is void). A journal left behind would
         * make the next writer in this directory wait for it to age
         * out, and `recover` would replay an intent nobody holds. */
        if let Some(j) = journal {
            if published && recorded {
                j.commit();
            } else {
                j.abandon();
            }
        }
        if !published {
            // P3 (AUDIT-2026-09-07): the old code left the tmp behind on
            // a failed rename — the exact leak the atomic-write scheme
            // exists to avoid.
            let _ = std::fs::remove_file(&tmp);
            r = qtsq::QTSQ_ERR_FORMAT;
        }
    } else {
        let _ = std::fs::remove_file(format!("{path}.tmp"));
    }
    r
}

