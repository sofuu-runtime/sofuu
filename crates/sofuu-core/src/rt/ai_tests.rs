// rt/ai_tests.rs — unit tests for rt/ai.rs (extracted in M4.7 to modularize ai.rs).

use super::*;
    use sofuu_ffi::bridge::{register_global_fn, JSCFunction};
    use sofuu_ffi::qjs::CtxPtr;

    /// Eval `src` on a bare context and return Some(exception-text) when it
    /// throws. JSON/JS strings are NUL-terminated buffers (the QuickJS
    /// reader peeks past input_len — see rlm/js_api.rs).
    /// Clear the embedded-runtime defaults another test may have installed
    /// on this worker thread. `embed_config` keeps per-thread runtime
    /// settings (from `sofuu_rt_new`) and process-global defaults (from
    /// model resolution); either one makes `ai.complete`/`ai.embed` see a
    /// model that this test deliberately did not configure, which is why
    /// these two failed only in the full parallel suite.
    fn clear_embed_defaults() {
        crate::embed_config::set_defaults(None, None, None);
        crate::embed_config::install_runtime_settings(
            false,
            None,
            false,
            Vec::new(),
            None,
            None,
            None,
            None,
        );
    }

    fn eval_exc(ctx: *mut JSContext, src: &str) -> Option<String> {
        let c_src = CString::new(src).unwrap();
        unsafe {
            let r = qjs::JS_Eval(
                ctx,
                c_src.as_ptr(),
                src.len(),
                c"<ai-test>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            let exc = if qjs::is_exception(r) {
                let e = qjs::JS_GetException(ctx);
                let p = qjs::sofuu_js_to_cstring(ctx, e);
                let msg = if p.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                };
                if !p.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, p);
                }
                qjs::sofuu_js_free_value(ctx, e);
                Some(msg)
            } else {
                None
            };
            qjs::sofuu_js_free_value(ctx, r);
            exc
        }
    }

    /// "No default model": complete/stream/embed with a missing or empty
    /// model must throw the actionable error (before any network work), and
    /// never substitute llama3/gpt-4o/nomic-embed-text behind the caller's
    /// back.
    #[test]
    fn missing_model_is_an_actionable_error() {
        /* Promise settlement and the rejection tracker use process-global
         * loop state; another engine test closing its loop mid-flight made
         * these two fail only in the full parallel suite. Serialize with the
         * same lock every other engine-booting test takes. */
        let _loop_guard = crate::rt::test_loop_lock();
        clear_embed_defaults();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null());
            // Register only the three entry points; the throw path runs
            // before any curl/loop state is touched.
            register_global_fn(ctx, "__ai_complete", js_ai_complete as JSCFunction);
            register_global_fn(ctx, "__ai_stream", js_ai_stream as JSCFunction);
            register_global_fn(ctx, "__ai_embed", js_ai_embed as JSCFunction);

            for (name, call) in [
                ("complete legacy+no model", r#"__ai_complete("hi")"#),
                ("complete empty model", r#"__ai_complete({ messages: [{ role: "user", content: "hi" }], provider: "openai", model: "" })"#),
                ("complete whitespace model", r#"__ai_complete({ messages: [{ role: "user", content: "hi" }], provider: "ollama", model: "   " })"#),
                ("stream no model", r#"__ai_stream({ messages: [{ role: "user", content: "hi" }], provider: "openai" })"#),
                /* H-E1: provider:"ollama" is local now (embeds offline), so
                 * the no-model throw moved to an explicit remote provider. */
                ("embed no model", r#"__ai_embed("hello", { provider: "openai" })"#),
            ] {
                let exc = eval_exc(ctx, call)
                    .unwrap_or_else(|| panic!("{name}: must throw, got success"));
                assert!(
                    exc.contains("No model configured"),
                    "{name}: expected the actionable no-model error, got: {exc}"
                );
            }

            // Sanity: WITH a model the no-model error is gone (the request
            // then proceeds to curl — not exercised here).
            let exc = eval_exc(
                ctx,
                r#"__ai_embed("hello", { provider: "anthropic", model: "m" })"#,
            )
            .expect("still throws (anthropic has no embeddings)");
            assert!(exc.contains("does not natively provide"), "{exc}");
            assert!(!exc.contains("No model configured"), "{exc}");

            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    /// H-E1: ai.embed defaults to bundled local (SEM2-64); explicit
    /// provider:"local" too; ai.embedBatch batches locally; unknown space
    /// throws; remote-without-model still throws the actionable error.
    #[test]
    fn embed_local_default_and_batch() {
        /* Promise settlement and the rejection tracker use process-global
         * loop state; another engine test closing its loop mid-flight made
         * these two fail only in the full parallel suite. Serialize with the
         * same lock every other engine-booting test takes. */
        let _loop_guard = crate::rt::test_loop_lock();
        clear_embed_defaults();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null());
            register_global_fn(ctx, "__ai_embed", js_ai_embed as JSCFunction);
            register_global_fn(ctx, "__ai_embedBatch", js_ai_embed_batch as JSCFunction);

            let run = |src: &str| -> JSValue {
                let c = CString::new(src).unwrap();
                qjs::JS_Eval(
                    ctx,
                    c.as_ptr(),
                    src.len(),
                    c"<embed-h1>".as_ptr(),
                    qjs::JS_EVAL_TYPE_GLOBAL,
                )
            };
            let pump = || {
                loop {
                    let mut ctx1: *mut JSContext = ptr::null_mut();
                    if qjs::JS_ExecutePendingJob(rt, &mut ctx1) <= 0 {
                        break;
                    }
                }
            };
            let read_int = |name: &str| -> i32 {
                let src = format!("globalThis.{name}");
                let c = CString::new(src).unwrap();
                let v = qjs::JS_Eval(
                    ctx,
                    c.as_ptr(),
                    c.as_bytes().len(),
                    c"<embed-h1>".as_ptr(),
                    qjs::JS_EVAL_TYPE_GLOBAL,
                );
                let mut d: i32 = -999;
                qjs::JS_ToInt32(ctx, &mut d, v);
                qjs::sofuu_js_free_value(ctx, v);
                d
            };
            let read_f64 = |name: &str| -> f64 {
                let src = format!("globalThis.{name}");
                let c = CString::new(src).unwrap();
                let v = qjs::JS_Eval(
                    ctx,
                    c.as_ptr(),
                    c.as_bytes().len(),
                    c"<embed-h1>".as_ptr(),
                    qjs::JS_EVAL_TYPE_GLOBAL,
                );
                let mut d: f64 = f64::NAN;
                qjs::JS_ToFloat64(ctx, &mut d, v);
                qjs::sofuu_js_free_value(ctx, v);
                d
            };

            // 1. Bare call → local SEM2, 64 dims.
            let r = run("globalThis.__r=null; __ai_embed('hello world').then(v=>{globalThis.__r=v.length});");
            assert!(!qjs::is_exception(r), "bare ai.embed must not throw");
            qjs::sofuu_js_free_value(ctx, r);
            pump();
            assert_eq!(read_int("__r"), 64, "default space is SEM2-64");

            // 2. Explicit provider:"local" → same.
            let r = run("globalThis.__r2=null; __ai_embed('hello world',{provider:'local'}).then(v=>{globalThis.__r2=v.length});");
            assert!(!qjs::is_exception(r));
            qjs::sofuu_js_free_value(ctx, r);
            pump();
            assert_eq!(read_int("__r2"), 64);

            // 3. Deterministic: same text → identical first element.
            let r = run("globalThis.__f1=null; globalThis.__f2=null; __ai_embed('same').then(v=>{globalThis.__f1=v[0];}); __ai_embed('same').then(v=>{globalThis.__f2=v[0];});");
            qjs::sofuu_js_free_value(ctx, r);
            pump();
            assert_eq!(read_f64("__f1").to_bits(), read_f64("__f2").to_bits(), "local embeds are deterministic");

            // 4. Space opt: hash-768 → 768 dims.
            let r = run("globalThis.__h=null; __ai_embed('x',{space:'hash-768'}).then(v=>{globalThis.__h=v.length});");
            assert!(!qjs::is_exception(r));
            qjs::sofuu_js_free_value(ctx, r);
            pump();
            assert_eq!(read_int("__h"), 768);

            // 5. Batch: 3 inputs → Array of 3 × 64-dim.
            let r = run("globalThis.__n=null; globalThis.__d=null; __ai_embedBatch(['a','b','c']).then(v=>{globalThis.__n=v.length; globalThis.__d=v[0].length;});");
            assert!(!qjs::is_exception(r));
            qjs::sofuu_js_free_value(ctx, r);
            pump();
            assert_eq!(read_int("__n"), 3);
            assert_eq!(read_int("__d"), 64);

            // 6. Unknown space throws (arg validation, sync).
            let exc = eval_exc(ctx, "__ai_embed('x',{space:'nope'})")
                .expect("unknown space must throw");
            assert!(exc.contains("unknown space"), "{exc}");

            // 7. Remote without model still throws the actionable error.
            let exc = eval_exc(ctx, "__ai_embed('x',{provider:'openai'})")
                .expect("remote embed without model must throw");
            assert!(exc.contains("No model configured"), "{exc}");

            // 8. Batch rejects remote + non-array input.
            let exc = eval_exc(ctx, "__ai_embedBatch(['a'],{provider:'openai',model:'m'})")
                .expect("remote batch must throw");
            assert!(exc.contains("local-only"), "{exc}");
            let exc = eval_exc(ctx, "__ai_embedBatch('nope')")
                .expect("non-array batch must throw");
            assert!(exc.contains("array of strings"), "{exc}");

            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    /// M2: bridge base64 decoding (strict alphabet, pad rules).
    #[test]
    fn audio_b64_decode_vectors() {
        assert_eq!(b64_decode("QUJD").as_deref(), Some(&[65u8, 66, 67][..]));
        assert_eq!(b64_decode("QUJDRA==").as_deref(), Some(&[65u8, 66, 67, 68][..]));
        assert_eq!(b64_decode("YWI=").as_deref(), Some(&[97u8, 98][..]));
        assert_eq!(b64_decode("+/+/").as_deref(), Some(&[251u8, 255, 191][..]));
        for bad in ["", "ABC", "AB=C", "A===", "AB C", "AB-C", "QUJD RQ==", "===="] {
            assert!(b64_decode(bad).is_none(), "{bad:?} must refuse");
        }
    }

    /// M2: transcribe/speak arg validation throws before any network work.
    /// (Transfer protocol framing is covered by tests/voice_test.js as a protocol fixture; live transfer coverage is reported BLOCKED when unconfigured.)
    #[test]
    fn audio_arg_validation() {
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null());
            register_global_fn(ctx, "__ai_transcribe", js_ai_transcribe as JSCFunction);
            register_global_fn(ctx, "__ai_speak", js_ai_speak as JSCFunction);

            for (name, call, want) in [
                ("transcribe no args", "__ai_transcribe()", "expected audio bytes"),
                ("transcribe non-bytes", "__ai_transcribe('nope')", "expected audio bytes"),
                (
                    "transcribe local",
                    "__ai_transcribe(new Uint8Array([1,2,3]), {provider:'local', model:'m'})",
                    "no bundled speech model",
                ),
                (
                    "transcribe anthropic",
                    "__ai_transcribe(new Uint8Array([1,2,3]), {provider:'anthropic', model:'m'})",
                    "no audio API",
                ),
                (
                    "transcribe remote no model",
                    "__ai_transcribe(new Uint8Array([1,2,3]), {provider:'openai'})",
                    "No model configured",
                ),
                ("speak no args", "__ai_speak()", "expected a string"),
                ("speak empty", "__ai_speak('   ')", "must not be empty"),
                ("speak bad format", "__ai_speak('hi', {provider:'openai', model:'m', base_url:'http://x/', format:'exe'})", "mp3|opus"),
                (
                    "speak remote no model",
                    "__ai_speak('hi', {provider:'openai'})",
                    "No model configured",
                ),
            ] {
                let exc = eval_exc(ctx, call)
                    .unwrap_or_else(|| panic!("{name}: must throw, got success"));
                assert!(exc.contains(want), "{name}: want {want:?}, got: {exc}");
            }

            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    /// F4b: Anthropic streamed tool_use events must reshape into OpenAI
    /// delta fragments (index/id/function.name on content_block_start,
    /// concatenated function.arguments on input_json_delta), and non-tool
    /// events (text blocks, message bookkeeping) must yield nothing.
    #[test]
    fn anthropic_tool_fragments_shapes() {
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null());

            let frag_json = |event: &str| -> Option<String> {
                let c = CString::new(event).unwrap_or_default();
                let ev = qjs::JS_ParseJSON(ctx, c.as_ptr(), event.len(), c"<f4b>".as_ptr());
                assert!(!qjs::is_exception(ev), "parse: {event}");
                let out = anthropic_tool_fragments(ctx, ev).map(|arr| {
                    let j = qjs::JS_JSONStringify(
                        ctx,
                        arr,
                        qjs::sofuu_js_undefined(),
                        qjs::sofuu_js_undefined(),
                    );
                    let p = qjs::sofuu_js_to_cstring(ctx, j);
                    let s = if p.is_null() {
                        String::new()
                    } else {
                        CStr::from_ptr(p).to_string_lossy().into_owned()
                    };
                    if !p.is_null() {
                        qjs::sofuu_js_free_cstring(ctx, p);
                    }
                    qjs::sofuu_js_free_value(ctx, j);
                    qjs::sofuu_js_free_value(ctx, arr);
                    s
                });
                qjs::sofuu_js_free_value(ctx, ev);
                out
            };

            // Tool block opens: id + name, empty arguments.
            assert_eq!(
                frag_json(r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_01A","name":"get_weather","input":{}}}"#)
                    .as_deref(),
                Some(r#"[{"index":1,"type":"function","id":"toolu_01A","function":{"name":"get_weather","arguments":""}}]"#)
            );
            // Argument fragments carry only index + arguments (merged by
            // the JS side; key is the shared block index).
            assert_eq!(
                frag_json(r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"Paris\"}"}}"#)
                    .as_deref(),
                Some(r#"[{"index":1,"type":"function","function":{"arguments":"{\"city\":\"Paris\"}"}}]"#)
            );
            // Non-tool events yield nothing.
            assert_eq!(frag_json(r#"{"type":"message_start","message":{}}"#), None);
            assert_eq!(
                frag_json(r#"{"type":"content_block_start","index":0,"content_block":{"type":"text"}}"#),
                None
            );
            assert_eq!(
                frag_json(r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#),
                None
            );
            assert_eq!(frag_json(r#"{"type":"content_block_stop","index":1}"#), None);

            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }
    #[test]
    fn tool_call_roundtrip_serialized_on_both_formats() {
        let tc_json = r#"[{"id":"call_1","type":"function","function":{"name":"mock_tool","arguments":"{\"x\":1}"}}]"#;
        let msgs = vec![
            AiMessage {
                role: Some("assistant".into()),
                content: None,
                tool_calls: Some(tc_json.to_string()),
                tool_call_id: None,
            images: Vec::new(),
            audio: Vec::new(),
    },
            AiMessage {
                role: Some("tool".into()),
                content: Some("tool result".into()),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
            images: Vec::new(),
            audio: Vec::new(),
    },
        ];
        let mk = |provider: Provider| AiRequestConfig {
            provider,
            model: Some("m".into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: msgs.clone(),
            tools: vec![],
            cache_anchor: None,
        };

        // OpenAI-compatible
        let oa = build_openai_body_v2(&mk(Provider::OpenAi));
        assert!(oa.contains("\"tool_calls\":["), "openai body must carry tool_calls: {oa}");
        assert!(oa.contains("\"tool_call_id\":\"call_1\""), "openai body must carry tool_call_id: {oa}");
        assert!(oa.contains("mock_tool"), "openai body must carry the tool name: {oa}");

        // Anthropic
        let an = build_anthropic_body_v2(&mk(Provider::Anthropic));
        assert!(an.contains("\"type\":\"tool_use\""), "anthropic body must carry tool_use: {an}");
        assert!(an.contains("\"type\":\"tool_result\""), "anthropic body must carry tool_result: {an}");
        assert!(an.contains("call_1"), "anthropic body must carry the tool id: {an}");
        assert!(an.contains("mock_tool"), "anthropic body must carry the tool name: {an}");
    }

    /// P2 multimodal: images on a user message become wire content parts —
    /// OpenAI image_url parts, Anthropic base64 image blocks. Text-only
    /// messages keep the plain-string shape byte-for-byte.
    #[test]
    fn image_parts_on_both_wires() {
        let mk = |provider: Provider| AiRequestConfig {
            provider,
            model: Some("m".into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            tools: vec![],
            messages: vec![AiMessage {
                role: Some("user".into()),
                content: Some("what is this?".into()),
                tool_calls: None,
                tool_call_id: None,
                images: vec![
                    "data:image/png;base64,AAAA".into(),
                    "data:image/jpeg;base64,BBBB".into(),
                ],
                audio: Vec::new(),
            }],
            cache_anchor: None,
        };
        let oa = build_openai_body_v2(&mk(Provider::OpenAi));
        assert!(oa.contains("\"content\":[{\"type\":\"text\",\"text\":\"what is this?\"}"), "openai text part: {oa}");
        assert!(oa.contains("\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}"), "openai image part: {oa}");
        assert!(oa.contains("data:image/jpeg;base64,BBBB"), "both images carried: {oa}");

        let an = build_anthropic_body_v2(&mk(Provider::Anthropic));
        assert!(an.contains("\"type\":\"text\",\"text\":\"what is this?\""), "anthropic text block: {an}");
        assert!(an.contains("\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"AAAA\"}"), "anthropic image block: {an}");
        assert!(an.contains("\"media_type\":\"image/jpeg\""), "jpeg media type: {an}");

        // Text-only messages stay plain-string content.
        let mk_plain = |provider: Provider| {
            let mut c = mk(provider);
            c.messages[0].images = Vec::new();
            c
        };
        let oa2 = build_openai_body_v2(&mk_plain(Provider::OpenAi));
        assert!(oa2.contains("\"content\":\"what is this?\""), "plain shape preserved: {oa2}");
        assert!(!oa2.contains("image_url"), "no image parts on text-only: {oa2}");
    }

    /// Zero-evidence guard: a flat config max_tokens on a model the
    /// registry, the listing AND learned limits all know nothing about is
    /// OMITTED (endpoint default) — the empty-gateway class. With evidence
    /// (a listing entry), config rides clamped as usual.
    #[test]
    fn zero_evidence_model_omits_flat_config_max_tokens() {
        /* Mutates the process-global learned/discovered stores: hold the
         * shared ML test lock (the alloc-policy and discovered-caps tests
         * clear/ingest the same stores) for the whole body. */
        let _ml = crate::ml::TEST_LOCK.lock().unwrap();
        crate::ml::alloc::policy::clear_learned();
        crate::rt::model_caps_discovered::clear();
        let mk = |provider: Provider| AiRequestConfig {
            provider,
            model: Some("totally/unknown-empty-model".into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens: 384_000,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            tools: vec![],
            messages: vec![AiMessage {
                role: Some("user".into()),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
                images: Vec::new(),
                audio: Vec::new(),
            }],
            cache_anchor: None,
        };
        let body = build_openai_body_v2(&mk(Provider::OpenAi));
        assert!(!body.contains("\"max_tokens\""), "flat cap must be omitted for a zero-evidence model: {body}");
        // With evidence (discovered listing), config rides — clamped.
        let listing = serde_json::json!({
            "data": [ { "id": "totally/unknown-empty-model",
                        "context_length": 131072,
                        "top_provider": { "max_completion_tokens": 8192 } } ]
        });
        crate::rt::model_caps_discovered::ingest_listing("https://gw-evidence.example/v1", &listing);
        let mk_ev = |provider: Provider| {
            let mut c = mk(provider);
            c.base_url = Some("https://gw-evidence.example/v1".into());
            c
        };
        let body2 = build_openai_body_v2(&mk_ev(Provider::OpenAi));
        assert!(body2.contains("\"max_tokens\":8192"), "evidence-backed clamp applies: {body2}");
        crate::rt::model_caps_discovered::clear();
    }

    /// parse_image_urls: data URLs only, capped count + size.
    #[test]
    fn image_parser_caps_and_filters() {
        assert_eq!(parse_image_urls(None).len(), 0);
        assert_eq!(parse_image_urls(Some("[]")).len(), 0);
        let ok = "[\"data:image/png;base64,AA\",\"https://x/y.png\"]";
        let v = parse_image_urls(Some(ok));
        assert_eq!(v.len(), 1, "non-data URLs dropped: {v:?}");
        let big = format!("[\"{}\"]", format!("data:image/png;base64,{}", "A".repeat(9 * 1024 * 1024)));
        assert_eq!(parse_image_urls(Some(&big)).len(), 0, "oversized dropped");
    }

    /// P6 (PLAN-MEMORY-TOKENS): the anthropic wire carries the stable
    /// prefix as a cacheable system content block + a marker on the LAST
    /// tool; a LEADING system message is hoisted into that block (the
    /// agent/chat drivers send OpenAI-shaped messages); the OpenAI wire
    /// stays byte-shape unchanged (no cache_control — automatic prefix
    /// caching needs nothing).
    #[test]
    fn anthropic_prefix_cache_markers_and_system_hoist() {
        let mk = |provider: Provider| AiRequestConfig {
            provider,
            model: Some("m".into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: vec![
                AiMessage {
                    role: Some("system".into()),
                    content: Some("Sofuu coding agent.".into()),
                    tool_calls: None,
                    tool_call_id: None,
                images: Vec::new(),
                audio: Vec::new(),
    },
                AiMessage {
                    role: Some("user".into()),
                    content: Some("hello".into()),
                    tool_calls: None,
                    tool_call_id: None,
                images: Vec::new(),
                audio: Vec::new(),
    },
            ],
            tools: vec![
                AiToolDef {
                    name: Some("first_tool".into()),
                    description: Some("a".into()),
                    parameters_json: Some("{}".into()),
                },
                AiToolDef {
                    name: Some("last_tool".into()),
                    description: Some("b".into()),
                    parameters_json: Some("{}".into()),
                },
            ],
            cache_anchor: None,
        };

        let an = build_anthropic_body_v2(&mk(Provider::Anthropic));
        // System hoisted into a single cacheable block…
        assert!(an.contains(
            "\"system\":[{\"type\":\"text\",\"text\":\"Sofuu coding agent.\",\"cache_control\":{\"type\":\"ephemeral\"}}]"
        ), "system block with marker: {an}");
        // …exactly once, and NOT duplicated as a user-role turn.
        assert_eq!(an.matches("\"cache_control\"").count(), 2, "one system marker + one last-tool marker: {an}");
        assert!(!an.contains("\"role\":\"system\""), "leading system hoisted out of messages: {an}");
        assert!(an.contains("\"content\":\"hello\""), "user message intact: {an}");
        // Marker only on the LAST tool.
        let last_pos = an.find("last_tool").unwrap();
        let first_pos = an.find("first_tool").unwrap();
        let marker_after_last = an[last_pos..].contains("\"cache_control\"");
        let marker_between = an[first_pos..last_pos].contains("\"cache_control\"");
        assert!(marker_after_last && !marker_between, "marker on last tool only: {an}");

        // Explicit opts.system wins over the leading messages[0] hoist.
        let mut explicit = mk(Provider::Anthropic);
        explicit.system_prompt = Some("explicit wins".into());
        let an2 = build_anthropic_body_v2(&explicit);
        assert!(an2.contains("\"text\":\"explicit wins\""), "{an2}");

        // OpenAI wire: untouched by P6.
        let oa = build_openai_body_v2(&mk(Provider::OpenAi));
        assert!(oa.contains("\"role\":\"system\",\"content\":\"Sofuu coding agent.\""), "{oa}");
        assert!(!oa.contains("cache_control"), "openai wire stays cache-free: {oa}");
    }

    /// P1.2 (2026-10-15): the rolling cache breakpoint. With
    /// `cache_anchor = Some(n)`, exactly ONE extra marker rides the last
    /// content block of the n-th message (after plain-turn merging), so
    /// every round re-bills only the growth. Without an anchor: the
    /// historical 2 markers (system + last tool). OpenAI stays cache-free
    /// either way. Anchor points at a merged-away plain row: the marker
    /// lands on the row it joined.
    #[test]
    fn anthropic_rolling_cache_breakpoint() {
        let mk = |anchor: Option<usize>| AiRequestConfig {
            provider: Provider::Anthropic,
            model: Some("m".into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: vec![
                AiMessage {
                    role: Some("system".into()),
                    content: Some("Sofuu coding agent.".into()),
                    tool_calls: None,
                    tool_call_id: None,
                    images: Vec::new(),
                    audio: Vec::new(),
                },
                /* two adjacent plain user messages → merged into one turn;
                 * an anchor at count 3 points at the row they joined. */
                AiMessage {
                    role: Some("user".into()),
                    content: Some("part one.".into()),
                    tool_calls: None,
                    tool_call_id: None,
                    images: Vec::new(),
                    audio: Vec::new(),
                },
                AiMessage {
                    role: Some("user".into()),
                    content: Some("part two.".into()),
                    tool_calls: None,
                    tool_call_id: None,
                    images: Vec::new(),
                    audio: Vec::new(),
                },
                AiMessage {
                    role: Some("assistant".into()),
                    content: Some("done.".into()),
                    tool_calls: None,
                    tool_call_id: None,
                    images: Vec::new(),
                    audio: Vec::new(),
                },
            ],
            tools: Vec::new(),
            cache_anchor: anchor,
        };

        // Anchor at count 3 → the merged user turn carries the marker next
        // to the system marker; the trailing assistant turn does not.
        let an = build_anthropic_body_v2(&mk(Some(3)));
        assert_eq!(
            an.matches("\"cache_control\"").count(),
            2,
            "system + merged-user-turn marker only: {an}"
        );
        let merged_row = an.find("part one.").unwrap();
        let marker_in_row = an[merged_row..an.find("done.").unwrap()]
            .contains("\"cache_control\":{\"type\":\"ephemeral\"}");
        assert!(marker_in_row, "marker on the merged row the anchor points at: {an}");
        // It is a content-BLOCK form (marker inside one block), not a bare string.
        assert!(
            an.contains("\"content\":[{\"type\":\"text\",\"text\":\"part one.\\n\\npart two.\",\"cache_control\":{\"type\":\"ephemeral\"}}]"),
            "anchored plain row emitted as a marked block: {an}"
        );

        // No anchor → the historical 2 markers (system + last tool; here
        // no tools → just the system marker).
        let an_none = build_anthropic_body_v2(&mk(None));
        assert_eq!(
            an_none.matches("\"cache_control\"").count(),
            1,
            "no anchor → no message markers: {an_none}"
        );
        assert!(
            an_none.contains("\"content\":\"part one.\\n\\npart two.\""),
            "unanchored plain rows stay bare-string content: {an_none}"
        );

        // OpenAI wire never carries the marker, anchor or not.
        let oa = build_openai_body_v2(&mk(Some(3)));
        assert!(!oa.contains("cache_control"), "openai stays cache-free: {oa}");
    }

    /// Anthropic requires alternating user/assistant turns. Adjacent plain
    /// same-role messages (ephemeral context + task on an empty history,
    /// compaction summary + user turn) must merge into ONE turn; structured
    /// tool messages are never merged.
    #[test]
    fn anthropic_merges_consecutive_same_role_turns() {
        let mk = |msgs: Vec<AiMessage>| AiRequestConfig {
            provider: Provider::Anthropic,
            model: Some("m".into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: msgs,
            tools: vec![],
            cache_anchor: None,
        };
        let plain = |role: &str, content: &str| AiMessage {
            role: Some(role.into()),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        images: Vec::new(),
        audio: Vec::new(),
    };

        // ctx + task on an empty history → one merged user turn.
        let b = build_anthropic_body_v2(&mk(vec![
            plain("system", "core"),
            plain("user", "Context from the shared brain:\n- fact"),
            plain("user", "the task"),
        ]));
        assert!(b.contains("Context from the shared brain:\\n- fact\\n\\nthe task"), "{b}");
        assert_eq!(b.matches("\"role\":\"user\"").count(), 1, "one merged user turn: {b}");

        // Compaction summary (system→user) + user turn merge too.
        let b = build_anthropic_body_v2(&mk(vec![
            plain("system", "core"),
            plain("system", "Prior conversation summary: X"),
            plain("user", "next question"),
        ]));
        assert_eq!(b.matches("\"role\":\"user\"").count(), 1, "{b}");
        assert!(b.contains("Prior conversation summary: X\\n\\nnext question"), "{b}");

        // Alternating roles stay separate.
        let b = build_anthropic_body_v2(&mk(vec![
            plain("user", "q1"),
            plain("assistant", "a1"),
            plain("user", "q2"),
        ]));
        assert_eq!(b.matches("\"role\":\"user\"").count(), 2, "{b}");
        assert_eq!(b.matches("\"role\":\"assistant\"").count(), 1, "{b}");

        // Structured tool messages are never merged.
        let b = build_anthropic_body_v2(&mk(vec![
            plain("user", "q"),
            AiMessage {
                role: Some("assistant".into()),
                content: None,
                tool_calls: Some(r#"[{"id":"c1","type":"function","function":{"name":"t","arguments":"{}"}}]"#.into()),
                tool_call_id: None,
            images: Vec::new(),
            audio: Vec::new(),
    },
            AiMessage {
                role: Some("tool".into()),
                content: Some("result".into()),
                tool_calls: None,
                tool_call_id: Some("c1".into()),
            images: Vec::new(),
            audio: Vec::new(),
    },
        ]));
        assert!(b.contains("\"type\":\"tool_use\""), "{b}");
        assert!(b.contains("\"type\":\"tool_result\""), "{b}");
    }

    /// P6 integration: two turns that differ ONLY in the last user message
    /// must produce byte-identical request bodies up to that message — the
    /// stable prefix every backend's cache (OpenAI auto, Anthropic markers,
    /// local KV reuse) anchors on. Nothing dynamic may leak ahead of it.
    #[test]
    fn prefix_is_byte_identical_across_turns() {
        let mk = |provider: Provider, task: &str| AiRequestConfig {
            provider,
            model: Some("m".into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: vec![
                AiMessage {
                    role: Some("system".into()),
                    content: Some("Sofuu coding agent. Be direct and concise.".into()),
                    tool_calls: None,
                    tool_call_id: None,
                images: Vec::new(),
                audio: Vec::new(),
    },
                AiMessage {
                    role: Some("user".into()),
                    content: Some("turn one question".into()),
                    tool_calls: None,
                    tool_call_id: None,
                images: Vec::new(),
                audio: Vec::new(),
    },
                AiMessage {
                    role: Some("assistant".into()),
                    content: Some("turn one answer".into()),
                    tool_calls: None,
                    tool_call_id: None,
                images: Vec::new(),
                audio: Vec::new(),
    },
                AiMessage {
                    role: Some("user".into()),
                    content: Some(task.into()),
                    tool_calls: None,
                    tool_call_id: None,
                images: Vec::new(),
                audio: Vec::new(),
    },
            ],
            tools: vec![AiToolDef {
                name: Some("read_file".into()),
                description: Some("read a file".into()),
                parameters_json: Some("{}".into()),
            }],
            cache_anchor: None,
        };

        for (name, provider, build) in [
            ("openai", Provider::OpenAi, build_openai_body_v2 as fn(&AiRequestConfig) -> String),
            ("anthropic", Provider::Anthropic, build_anthropic_body_v2 as fn(&AiRequestConfig) -> String),
        ] {
            let a = build(&mk(provider, "turn two question A"));
            let b = build(&mk(provider, "turn two question B"));
            let common = a
                .bytes()
                .zip(b.bytes())
                .take_while(|(x, y)| x == y)
                .count();
            /* The divergence must be exactly at the last user message —
             * everything before it (system, tools, history) is stable.
             * common >= diverge_at means the first differing byte is at or
             * after the last user message starts; common < len means the
             * bodies do actually differ (at the A/B char). */
            let diverge_at = a.rfind("turn two question").unwrap();
            assert!(
                common >= diverge_at && common < a.len(),
                "{name}: prefix diverged before the last user message (common={common}, last-user starts at {diverge_at})\nA: {a}\nB: {b}"
            );
            assert!(common > 100, "{name}: suspiciously short stable prefix ({common})");
        }
    }

    /// Anthropic thinking budgets are CAPABILITY-SCALED (model_caps): a
    /// 64k sonnet-class model gets real proportional budgets, unknown
    /// models derive capacity from max_tokens, and non-thinking models
    /// never emit a thinking block.
    #[test]
    fn anthropic_thinking_budget_mapping() {
        let base = |effort: &str, model: &str, max_tokens: i32| AiRequestConfig {
            provider: Provider::Anthropic,
            model: Some(model.into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: Some(effort.into()),
            max_tokens,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: vec![],
            tools: vec![],
            cache_anchor: None,
        };
        // sonnet: thinking from ctx 200k*0.30=60k, max 90% => 54000, output stays 64k (output-only)
        let b = build_anthropic_body_v2(&base("max", "claude-sonnet-4-6", 0));
        assert!(b.contains("\"max_tokens\":64000"), "dynamic max_tokens from caps: {b}");
        assert!(b.contains("\"budget_tokens\":54000"), "ctx-derived max budget (60000*0.9): {b}");
        let b = build_anthropic_body_v2(&base("low", "claude-sonnet-4-6", 0));
        assert!(b.contains("\"budget_tokens\":3750"), "ctx-derived low budget (60000/16): {b}");

        // Explicit /maxout wins but thinking still ctx-derived, capped to max-10% to satisfy wire
        let b = build_anthropic_body_v2(&base("max", "claude-sonnet-4-6", 8_192));
        assert!(b.contains("\"max_tokens\":8192"), "explicit override: {b}");
        assert!(b.contains("\"budget_tokens\":7372"), "ctx-derived 54000 capped to max-10% (7372): {b}");

        // Unknown model: required max_tokens is the alloc gate's
        // conservative window-derived bound (4096), never an
        // endpoint-shaped assumption; thinking is capped to max-10% to
        // satisfy the wire.
        let b = build_anthropic_body_v2(&base("high", "weird-model-9000", 0));
        assert!(b.contains("\"max_tokens\":4096"), "unknown-model conservative max: {b}");
        assert!(b.contains("\"budget_tokens\":3686"), "thinking capped to max-10% (3686): {b}");

        // Layer 0: an explicit /maxout above the model's hard output cap
        // is clamped DOWN to the cap — the wire never carries an
        // oversized max_tokens.
        let b = build_anthropic_body_v2(&base("max", "claude-sonnet-4-6", 999_999));
        assert!(b.contains("\"max_tokens\":64000"), "override clamped to caps: {b}");

        // Any model on Anthropic can use thinking now (endpoint-driven 64k, not per-family)
        for effort in ["low", "medium", "high", "max"] {
            let b = build_anthropic_body_v2(&base(effort, "claude-3-5-haiku", 0));
            assert!(b.contains("\"thinking\":"), "{effort} on Anthropic now allowed for any model: {b}");
        }

        // effort off → no thinking block even on thinking models.
        let b = build_anthropic_body_v2(&base("off", "claude-sonnet-4-6", 0));
        assert!(!b.contains("\"thinking\":"), "off omits thinking: {b}");
    }

    /// OpenAI wire: reasoning_effort is capability-aware — unsupported
    /// levels fall back to the highest supported level ("max" → "high"),
    /// non-reasoning models omit it, and reasoning families carry
    /// `max_completion_tokens` instead of `max_tokens`.
    #[test]
    fn openai_effort_and_output_param_wiring() {
        let cfg = |model: &str, effort: Option<&str>| AiRequestConfig {
            provider: Provider::OpenAi,
            model: Some(model.into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: effort.map(Into::into),
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: vec![],
            tools: vec![],
            cache_anchor: None,
        };
        let b = build_openai_body_v2(&cfg("gpt-5", Some("max")));
        assert!(b.contains("\"reasoning_effort\":\"high\""), "max falls back to high: {b}");
        assert!(b.contains("\"max_completion_tokens\":128000"), "reasoning family param name + dynamic cap: {b}");
        assert!(!b.contains("\"max_tokens\":"), "no legacy field on reasoning families: {b}");

        let b = build_openai_body_v2(&cfg("gpt-4o", Some("max")));
        assert!(!b.contains("reasoning_effort"), "non-reasoning model omits effort: {b}");
        assert!(b.contains("\"max_tokens\":16384"), "dynamic cap via legacy name: {b}");

        let b = build_openai_body_v2(&cfg("o3", Some("medium")));
        assert!(b.contains("\"reasoning_effort\":\"medium\""), "supported level passes through: {b}");
        assert!(b.contains("\"max_completion_tokens\":100000"), "{b}");

        // Unknown model + no explicit config → omit the output cap and effort entirely
        // (the endpoint applies its own default; nothing is hardcoded, no assumption).
        let b = build_openai_body_v2(&cfg("mystery-model", Some("high")));
        assert!(!b.contains("\"max_tokens\":"), "{b}");
        assert!(!b.contains("max_completion_tokens"), "{b}");
        assert!(!b.contains("reasoning_effort"), "unknown on OpenAI omits effort: {b}");
    }

    /// Layer 0 through the ENDPOINT-AWARE ladder: caps the endpoint itself
    /// published for this exact model (discovered store, keyed by
    /// base_url) clamp an oversized explicit config and supply unknown
    /// models' numbers. The registry stays the fallback when nothing
    /// was discovered. This is the exact "config does not respect the
    /// selected model" failure class — an explicit max_tokens above the
    /// endpoint's real cap must never reach the wire.
    #[test]
    fn openai_body_clamps_via_discovered_endpoint_caps() {
        /* Same shared ML test lock — see the zero-evidence test above. */
        let _ml = crate::ml::TEST_LOCK.lock().unwrap();
        crate::rt::model_caps_discovered::clear();
        let listing = serde_json::json!({
            "data": [
                { "id": "any/unknown-model:free",
                  "context_length": 65536,
                  "top_provider": { "max_completion_tokens": 8192 } },
                { "id": "gpt-4o", "context_length": 32000, "max_tokens": 4096 }
            ]
        });
        assert_eq!(
            crate::rt::model_caps_discovered::ingest_listing("https://gw.example.com/v1", &listing),
            2
        );

        let cfg = |model: &str, base_url: Option<&str>, max_tokens: i32| AiRequestConfig {
            provider: Provider::Custom,
            model: Some(model.into()),
            api_key: None,
            base_url: base_url.map(Into::into),
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: None,
            max_tokens,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: vec![],
            tools: vec![],
            cache_anchor: None,
        };

        // The liquid-400 class: unknown model + config maxout 384000 vs an
        // endpoint that publishes 8192. The wire must carry 8192.
        //
        // `:free` is a reasoning family in the registry, so the OpenAI wire
        // carries `max_completion_tokens` rather than legacy `max_tokens`;
        // the assertion is about the CLAMP, not the parameter spelling.
        let has_cap_8192 = |b: &str| {
            b.contains("\"max_tokens\":8192") || b.contains("\"max_completion_tokens\":8192")
        };
        let b = build_openai_body_v2(&cfg(
            "any/unknown-model:free",
            Some("https://gw.example.com/v1/chat/completions"),
            384_000,
        ));
        assert!(has_cap_8192(&b), "oversized config clamped to the endpoint's real cap: {b}");

        // Same model, NO explicit config → the discovered cap supplies it.
        let b = build_openai_body_v2(&cfg(
            "any/unknown-model:free",
            Some("https://gw.example.com/v1"),
            0,
        ));
        assert!(has_cap_8192(&b), "discovered cap for an otherwise-unknown model: {b}");

        // A KNOWN registry family the endpoint hosts smaller: the
        // endpoint's numbers win over the name-keyed table.
        let b = build_openai_body_v2(&cfg("gpt-4o", Some("https://gw.example.com/v1"), 0));
        assert!(b.contains("\"max_tokens\":4096"), "gateway's real cap overrides the registry guess: {b}");

        // Without discovery at that root the registry number stands.
        let b = build_openai_body_v2(&cfg("gpt-4o", Some("https://other.example.com/v1"), 0));
        assert!(b.contains("\"max_tokens\":16384"), "registry cap when nothing discovered: {b}");

        // No base_url at all → historical registry behavior.
        let b = build_openai_body_v2(&cfg("gpt-4o", None, 0));
        assert!(b.contains("\"max_tokens\":16384"), "{b}");

        crate::rt::model_caps_discovered::clear();
    }

    /// Wires and model families are ORTHOGONAL: the openai endpoint
    /// carries most providers' non-OpenAI models, and an anthropic-format
    /// endpoint may serve non-Claude models. The builders must produce a
    /// sane body for ANY (wire × family) combination — limits from the
    /// registry, syntax from the wire.
    #[test]
    fn wires_and_model_families_are_orthogonal() {
        let cfg = |model: &str, profile: Provider, effort: Option<&str>| AiRequestConfig {
            provider: profile,
            model: Some(model.into()),
            api_key: None,
            base_url: None,
            profile: None,
            system_prompt: None,
            response_format: None,
            effort: effort.map(Into::into),
            max_tokens: 0,
            temperature: -1.0,
            top_p: -1.0,
            stream: false,
            timeout_ms: 0,
            threads: 0,
            messages: vec![],
            tools: vec![],
            cache_anchor: None,
        };

        // A NON-OpenAI model over the OpenAI endpoint (the common case):
        // dynamic cap via the legacy param name; effort folded to high.
        let b = build_openai_body_v2(&cfg("deepseek-chat", Provider::OpenAi, Some("max")));
        assert!(b.contains("\"max_tokens\":8192"), "{b}");
        assert!(!b.contains("max_completion_tokens"), "{b}");

        // A Claude model over the OpenAI endpoint (gateway-served): no
        // anthropic-style thinking block leaks through; effort passes as
        // the ladder-style parameter with max→high folding.
        let b = build_openai_body_v2(&cfg("claude-sonnet-4-6", Provider::Custom, Some("max")));
        assert!(b.contains("\"reasoning_effort\":\"high\""), "{b}");
        assert!(!b.contains("\"thinking\":"), "{b}");
        assert!(b.contains("\"max_tokens\":64000"), "claude caps still apply: {b}");

        // A non-Claude model over the Anthropic-format endpoint: syntax is
        // the wire's (budget block + required max_tokens), conservative
        // alloc bound for unknown models
        let b = build_anthropic_body_v2(&cfg("my-gateway-model", Provider::Custom, Some("high")));
        assert!(b.contains("\"max_tokens\":4096"), "anthropic conservative max for unknown: {b}");
        assert!(b.contains("\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":3686}"), "{b}");

        // A reasoning-family name on the Anthropic-format endpoint: budget
        // syntax wins (it's the wire's), capacity derived from max_tokens.
        let b = build_anthropic_body_v2(&cfg("gpt-5", Provider::Custom, Some("medium")));
        assert!(b.contains("\"thinking\":{\"type\":\"enabled\""), "{b}");
        assert!(!b.contains("reasoning_effort"), "{b}");
    }

    /// json_escape: escapes controls/JS line separators and NEVER corrupts
    /// non-ASCII text (the old byte-wise impl emitted Latin-1 mojibake).
    #[test]
    fn json_escape_preserves_utf8_and_escapes_controls() {
        assert_eq!(json_escape(None), "");
        assert_eq!(json_escape(Some("plain")), "plain");
        assert_eq!(json_escape(Some("a\"b\\c\nd\re\tf\x08g\x0ch")), "a\\\"b\\\\c\\nd\\re\\tf\\bg\\fh");
        assert_eq!(json_escape(Some("caf\u{e9} \u{4e2d}\u{6587} \u{1f600}")), "caf\u{e9} \u{4e2d}\u{6587} \u{1f600}");
        assert_eq!(json_escape(Some("\u{2028}sep\u{2029}")), "\\u2028sep\\u2029");
        assert_eq!(json_escape(Some("\u{01}ctrl")), "\\u0001ctrl");
    }

    /// net-10 (AUDIT-2026-09-07): a quote/backslash in a tool NAME (MCP tool
    /// names are external input) must not break the request JSON — both wire
    /// formats escape the name exactly like the description.
    #[test]
    fn tool_names_escaped_in_wire_json() {
        let evil = "evil\"name\\x";
        let mut cfg = AiRequestConfig::default();
        cfg.tools = vec![AiToolDef {
            name: Some(evil.into()),
            description: Some("d\"esc".into()),
            parameters_json: Some("{\"type\":\"object\"}".into()),
        }];

        for (label, build) in [
            ("openai", build_openai_body_v2 as fn(&AiRequestConfig) -> String),
            ("anthropic", build_anthropic_body_v2 as fn(&AiRequestConfig) -> String),
        ] {
            let b = build(&cfg);
            /* The full request body must still be well-formed JSON... */
            let v: serde_json::Value = serde_json::from_str(&b)
                .unwrap_or_else(|e| panic!("{label}: request body is not valid JSON ({e}): {b}"));
            /* ...and the name must round-trip through a REAL parser
             * (OpenAI nests it at tools[i].function.name, Anthropic at
             * tools[i].name directly). */
            let tools = v.get("tools").and_then(|t| t.as_array()).expect("tools array");
            assert_eq!(tools.len(), 1, "{label}");
            let node = if label == "openai" {
                tools[0].get("function").unwrap_or_else(|| panic!("{label}: tools[0].function missing: {b}"))
            } else {
                &tools[0]
            };
            let parsed_name = node
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or_else(|| panic!("{label}: tool name missing: {b}"));
            assert_eq!(parsed_name, evil, "{label}: tool name must round-trip: {b}");
            /* ...and the exact escaped rendering must be on the wire. */
            let escaped = format!("\"name\":\"{}\"", json_escape(Some(evil)));
            assert!(
                b.contains(&escaped),
                "{label}: escaped name form missing from wire: {b}"
            );
        }
    }

    /// strip_think_tags: strips REAL reasoning tags and never corrupts
    /// plain text that merely contains the words "thinking"/"response".
    #[test]
    fn strip_think_tags_handles_real_tags_only() {
        // Real <thinking> block stripped, answer kept.
        let (out, think) = strip_think_tags(b"<thinking>let me reason</thinking>The answer is 42.", 65536);
        assert_eq!(String::from_utf8(out).unwrap(), "The answer is 42.");
        assert_eq!(String::from_utf8(think).unwrap(), "let me reason");

        // Plain text with "thinking" / "response" as words must be preserved.
        let (out, _) = strip_think_tags(b"The model is thinking about the response now.", 65536);
        assert_eq!(String::from_utf8(out).unwrap(), "The model is thinking about the response now.");

        // Deepseek variant.
        let (out, think) = strip_think_tags(b"<|thinking|>secret<|/thinking|>public", 65536);
        assert_eq!(String::from_utf8(out).unwrap(), "public");
        assert_eq!(String::from_utf8(think).unwrap(), "secret");

        // <think> short form.
        let (out, think) = strip_think_tags(b"<think>hmm</think>done", 65536);
        assert_eq!(String::from_utf8(out).unwrap(), "done");
        assert_eq!(String::from_utf8(think).unwrap(), "hmm");

        // Unclosed tag: rest is thinking.
        let (out, think) = strip_think_tags(b"answer<thinking>never closed", 65536);
        assert_eq!(String::from_utf8(out).unwrap(), "answer");
        assert!(think.len() > 0);
    }

    // ── P1-1: js_ai_stream must release every local ref it takes off the
    // STREAM_FACTORY result on all paths. Before the fix, the setToolCalls
    // local leaked per stream — and because QuickJS treats refcount>0
    // objects as GC roots, that one ref pinned the whole factory closure
    // (queue, _resolve, iterator, all method closures) for the life of the
    // runtime. The request box's dups are freed by stream_req_destroy on
    // the error path, so the ONLY per-stream residue is the leaked local.

    #[repr(C)]
    struct JSMemoryUsage {
        malloc_size: i64, malloc_limit: i64, memory_used_size: i64,
        malloc_count: i64,
        memory_used_count: i64,
        atom_count: i64, atom_size: i64,
        str_count: i64, str_size: i64,
        obj_count: i64, obj_size: i64,
        prop_count: i64, prop_size: i64,
        shape_count: i64, shape_size: i64,
        js_func_count: i64, js_func_size: i64, js_func_code_size: i64,
        js_func_pc2line_count: i64, js_func_pc2line_size: i64,
        c_func_count: i64, array_count: i64,
        fast_array_count: i64, fast_array_elements: i64,
        binary_object_count: i64, binary_object_size: i64,
    }

    extern "C" {
        fn JS_ComputeMemoryUsage(rt: *mut qjs::JSRuntime, s: *mut JSMemoryUsage);
    }

    unsafe fn gc_obj_count(rt: *mut qjs::JSRuntime) -> i64 {
        qjs::JS_RunGC(rt);
        let mut m: JSMemoryUsage = std::mem::zeroed();
        JS_ComputeMemoryUsage(rt, &mut m);
        m.obj_count
    }

    unsafe fn read_global_i64(ctx: *mut JSContext, name: &CStr) -> i64 {
        let global = qjs::sofuu_js_get_global_object(ctx);
        let v = qjs::sofuu_js_get_property_str(ctx, global, name.as_ptr());
        qjs::sofuu_js_free_value(ctx, global);
        let mut out: i64 = -1;
        qjs::JS_ToInt64(ctx, &mut out, v);
        qjs::sofuu_js_free_value(ctx, v);
        out
    }

    /// Read a string global ("" when missing or not a string).
    unsafe fn read_global_str(ctx: *mut JSContext, name: &CStr) -> String {
        let global = qjs::sofuu_js_get_global_object(ctx);
        let v = qjs::sofuu_js_get_property_str(ctx, global, name.as_ptr());
        qjs::sofuu_js_free_value(ctx, global);
        let mut out = String::new();
        let p = qjs::sofuu_js_to_cstring(ctx, v);
        if !p.is_null() {
            out = CStr::from_ptr(p).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, p);
        }
        qjs::sofuu_js_free_value(ctx, v);
        out
    }

    /// N streams against 127.0.0.1:1 (connect refused instantly) each settle
    /// through error_fn → for-await throws → catch. Asserts every one settled
    /// and returns after the loop has fully drained.
    const STREAM_DRIVER: &str = r#"
        globalThis.settled = 0;
        async function drive(n) {
          for (let i = 0; i < n; i++) {
            try {
              for await (const c of __ai_stream({
                messages: [{ role: "user", content: "hi" }],
                provider: "probe",
                base_url: "http://127.0.0.1:1/v1/chat/completions",
                model: "m",
              })) { /* connect fails before any chunk */ }
            } catch (e) { /* expected: connect error surfaces here */ }
            globalThis.settled++;
          }
        }
        drive(N_STREAMS);
    "#;

    #[test]
    fn stream_error_path_does_not_retain_factory_objects() {
        unsafe {
            let _loop_guard = crate::rt::test_loop_lock();
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let _ctx_guard = CtxPtr::new(ctx);
            crate::rt::event_loop::sofuu_loop_init();
            register_global_fn(ctx, "__ai_stream", js_ai_stream as JSCFunction);

            // Warmup: settle 2 streams first so one-shot init (curl global,
            // multi handle, factory eval, function objects) and the first
            // poll/socket machinery are out of the measured window.
            let src = CString::new(STREAM_DRIVER.replacen("N_STREAMS", "2", 1)).unwrap();
            let r = qjs::JS_Eval(ctx, src.as_ptr(), src.as_bytes().len(),
                                 c"<p1-1-warmup>".as_ptr(), qjs::JS_EVAL_TYPE_GLOBAL);
            assert!(!qjs::is_exception(r), "warmup eval threw");
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60)));
            assert_eq!(read_global_i64(ctx, c"settled"), 2, "warmup streams must all settle");

            let before = gc_obj_count(rt);

            let src = CString::new(STREAM_DRIVER.replacen("N_STREAMS", "8", 1)).unwrap();
            let r = qjs::JS_Eval(ctx, src.as_ptr(), src.as_bytes().len(),
                                 c"<p1-1-measure>".as_ptr(), qjs::JS_EVAL_TYPE_GLOBAL);
            assert!(!qjs::is_exception(r), "measure eval threw");
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60)));
            assert_eq!(read_global_i64(ctx, c"settled"), 8, "measured streams must all settle");

            let after = gc_obj_count(rt);
            // A settled stream retains nothing: the box dups die in
            // stream_req_destroy and (with the fix) every local ref is
            // freed. Pre-fix each stream leaked the setToolCalls ref, pinning
            // the factory closure ≈ 10+ objects — 8 streams grew obj_count
            // by ~80+. Allow small fixed noise, not per-stream growth.
            assert!(
                after - before < 10,
                "stream objects retained across settled streams: {} → {} (delta {})",
                before, after, after - before
            );

            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    // ── net-11: error_fn must not fire after [DONE] ─────────────────────
    // The turn is already committed; pre-fix the CURLMSG_DONE error and the
    // HTTP ≥400 branches called error_fn even when done_fn had already
    // delivered the answer. The factory's post-done error is invisible to
    // its consumer (next() checks _done before _error), so the only
    // observable is the `new Error(msg)` inside factory error() — counted
    // via a globalThis.Error stub.
    //
    // Scenarios, each driven through js_ai_stream against a local server:
    //   trunc  = 200 + overlong Content-Length, SSE body, then FIN
    //            → curl CURLE_PARTIAL_FILE arrives after the body bytes.
    //   0. trunc WITH a trailing `data: [DONE]` — done fires during the
    //      write callback; the later PARTIAL_FILE error must be suppressed.
    //   1. trunc WITHOUT [DONE] — done never fired, the error must STILL
    //      surface through the iterator throw (the gate must not over-block).
    //   2. HTTP 400 with an exact-length body containing `data: [DONE]` —
    //      the write callback parses [DONE] regardless of status, so done
    //      fires first; the ≥400 error_fn must be suppressed.

    const NET11_DRIVER: &str = r#"
        globalThis.__errs = 0;
        globalThis.__errCaught = 0;
        globalThis.__errMsg = '';
        globalThis.__chunkText = '';
        globalThis.__settled = 0;
        async function drive() {
          try {
            for await (const c of __ai_stream({
              messages: [{ role: "user", content: "hi" }],
              provider: "probe",
              base_url: "__BASE__",
              model: "m",
            })) { globalThis.__chunkText += c.text; }
          } catch (e) {
            globalThis.__errCaught = 1;
            globalThis.__errMsg = String((e && e.message) || e);
          }
          globalThis.__settled = 1;
        }
        drive();
    "#;

    /// Serve one connection: `head` verbatim, then `body`, then FIN. The
    /// head carries whatever Content-Length the caller declared — an
    /// overlong one makes curl finish with CURLE_PARTIAL_FILE after the
    /// body bytes were delivered. Replies are constant bytes (never echo
    /// the request).
    fn net11_spawn_server(head: String, body: Vec<u8>) -> (u16, std::thread::JoinHandle<()>) {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let t = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = [0u8; 8192];
            let mut req = Vec::new();
            // Drain the request head (and small JSON body) until the
            // double CRLF terminator — then answer with constants.
            loop {
                match std::io::Read::read(&mut s, &mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        req.extend_from_slice(&buf[..n]);
                        if req.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = std::io::Write::write_all(&mut s, head.as_bytes());
            let _ = std::io::Write::write_all(&mut s, &body);
            let _ = s.shutdown(std::net::Shutdown::Write);
            // Give curl a moment to read before the full teardown.
            let _ = std::io::Read::read(&mut s, &mut buf);
            drop(s);
        });
        (port, t)
    }

    fn net11_head(status: &str, declared_len: usize) -> String {
        format!(
            "{status}\r\nContent-Type: text/event-stream\r\nContent-Length: {declared_len}\r\nConnection: close\r\n\r\n"
        )
    }

    /// Runtime with `__ai_stream` registered and the counting Error stub
    /// installed: factory error() does `new Error(msg)` and unqualified
    /// `Error` resolves from the global at call time, so every error_fn
    /// dispatch lands in the stub. Internal QuickJS errors (JS_Throw*)
    /// never construct through the user-visible global, so the count is
    /// exactly the factory error() calls.
    unsafe fn net11_new_ctx() -> (*mut qjs::JSRuntime, *mut JSContext, CtxPtr<'static>) {
        let rt = qjs::JS_NewRuntime();
        let ctx = qjs::JS_NewContext(rt);
        let guard = CtxPtr::new(ctx);
        crate::rt::event_loop::sofuu_loop_init();
        register_global_fn(ctx, "__ai_stream", js_ai_stream as JSCFunction);
        let stub = CString::new(
            r#"
            globalThis.__RealError = globalThis.Error;
            globalThis.Error = function (msg) {
              globalThis.__errs++;
              return new globalThis.__RealError(msg);
            };
            globalThis.Error.prototype = globalThis.__RealError.prototype;
        "#,
        )
        .unwrap();
        let r = qjs::JS_Eval(ctx, stub.as_ptr(), stub.as_bytes().len(),
                             c"<net11-stub>".as_ptr(), qjs::JS_EVAL_TYPE_GLOBAL);
        assert!(!qjs::is_exception(r), "stub eval threw");
        qjs::sofuu_js_free_value(ctx, r);
        (rt, ctx, guard)
    }

    /// Eval the driver against `port` and pump the loop until it settles.
    unsafe fn net11_drive(ctx: *mut JSContext, port: u16) {
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let src = CString::new(NET11_DRIVER.replacen("__BASE__", &url, 1)).unwrap();
        let r = qjs::JS_Eval(ctx, src.as_ptr(), src.as_bytes().len(),
                             c"<net11-drive>".as_ptr(), qjs::JS_EVAL_TYPE_GLOBAL);
        assert!(!qjs::is_exception(r), "driver eval threw");
        qjs::sofuu_js_free_value(ctx, r);
        crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60)));
    }

    unsafe fn net11_close(rt: *mut qjs::JSRuntime, ctx: *mut JSContext) {
        crate::rt::event_loop::sofuu_loop_close();
        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);
    }

    #[test]
    fn stream_post_done_error_suppressed_after_truncation() {
        let delta = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
        let mut body = delta.to_vec();
        body.extend_from_slice(b"data: [DONE]\n\n");
        // Declare far more than we send; the FIN then lands as
        // CURLE_PARTIAL_FILE — after done was already signalled.
        let (port, srv) =
            net11_spawn_server(net11_head("HTTP/1.1 200 OK", body.len() + 400), body);
        unsafe {
            // Poison-tolerant: an earlier net-11 test can panic while
            // holding the lock (deliberate negative-control failures) —
            // the loop state itself is per-test.
            let _loop_guard = crate::rt::TEST_LOOP_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let (rt, ctx, _g) = net11_new_ctx();
            net11_drive(ctx, port);
            let _ = srv.join();
            assert_eq!(read_global_i64(ctx, c"__settled"), 1, "stream must settle");
            assert_eq!(
                read_global_i64(ctx, c"__errs"), 0,
                "error_fn fired after [DONE] — the turn was already delivered"
            );
            assert_eq!(
                read_global_i64(ctx, c"__errCaught"), 0,
                "a clean [DONE] stream must not throw in the consumer"
            );
            assert_eq!(
                read_global_str(ctx, c"__chunkText"), "hi",
                "the delta before [DONE] must be delivered"
            );
            net11_close(rt, ctx);
        }
    }

    #[test]
    fn stream_truncation_without_done_still_errors() {
        // Same truncation, but the body ends without [DONE]: done never
        // fired, so the error must STILL surface (the gate must not
        // over-block a genuine failure).
        let body = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n".to_vec();
        let (port, srv) =
            net11_spawn_server(net11_head("HTTP/1.1 200 OK", body.len() + 400), body);
        unsafe {
            let _loop_guard = crate::rt::TEST_LOOP_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let (rt, ctx, _g) = net11_new_ctx();
            net11_drive(ctx, port);
            let _ = srv.join();
            assert_eq!(read_global_i64(ctx, c"__settled"), 1, "stream must settle");
            assert_eq!(
                read_global_i64(ctx, c"__errCaught"), 1,
                "a truncated stream without [DONE] must still surface an error"
            );
            assert!(
                read_global_i64(ctx, c"__errs") >= 1,
                "the gate must not suppress a genuine pre-done failure"
            );
            assert_eq!(
                read_global_str(ctx, c"__chunkText"), "hi",
                "the delta delivered before the truncation must not be lost"
            );
            net11_close(rt, ctx);
        }
    }

    #[test]
    fn stream_post_done_error_suppressed_http_400() {
        // HTTP 400 with an exact-length body containing `data: [DONE]` —
        // the write callback parses [DONE] regardless of status, so done
        // fires first and the ≥400 error_fn must be suppressed.
        let body = b"data: [DONE]\n\n".to_vec();
        let (port, srv) =
            net11_spawn_server(net11_head("HTTP/1.1 400 Bad Request", body.len()), body);
        unsafe {
            let _loop_guard = crate::rt::TEST_LOOP_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let (rt, ctx, _g) = net11_new_ctx();
            net11_drive(ctx, port);
            let _ = srv.join();
            assert_eq!(read_global_i64(ctx, c"__settled"), 1, "stream must settle");
            assert_eq!(
                read_global_i64(ctx, c"__errs"), 0,
                "the ≥400 error_fn fired after [DONE] — done already committed the turn"
            );
            assert_eq!(
                read_global_i64(ctx, c"__errCaught"), 0,
                "a stream that ended via [DONE] must not throw in the consumer"
            );
            net11_close(rt, ctx);
        }
    }

    /* ── C1: local tool-calling protocol ─────────────────────────── */

    fn c1_msg(role: &str, content: Option<&str>) -> AiMessage {
        AiMessage {
            role: Some(role.to_string()),
            content: content.map(str::to_string),
            tool_calls: None,
            tool_call_id: None,
            images: Vec::new(),
            audio: Vec::new(),
        }
    }

    #[test]
    fn chatml_renders_tools_block_into_system() {
        let tools = vec![AiToolDef {
            name: Some("read_file".to_string()),
            description: Some("Read a file".to_string()),
            parameters_json: Some("{\"type\":\"object\"}".to_string()),
        }];
        let msgs = vec![c1_msg("user", Some("hi"))];
        let out = format_chatml(&msgs, Some("sys"), &tools);
        assert!(out.starts_with("<|im_start|>system\nsys\n\n# Tools"), "{out}");
        assert!(out.contains("\"name\":\"read_file\""), "{out}");
        assert!(out.contains("\"description\":\"Read a file\""), "{out}");
        assert!(out.ends_with("<|im_start|>assistant\n"), "{out}");
    }

    #[test]
    fn chatml_tools_block_merges_into_existing_system_message() {
        let tools = vec![AiToolDef {
            name: Some("t".to_string()),
            description: None,
            parameters_json: None,
        }];
        let msgs = vec![c1_msg("system", Some("SYS")), c1_msg("user", Some("u"))];
        let out = format_chatml(&msgs, None, &tools);
        assert_eq!(out.matches("<|im_start|>system").count(), 1, "{out}");
        assert!(out.contains("<|im_start|>system\nSYS\n\n# Tools"), "{out}");
    }

    #[test]
    fn chatml_without_tools_is_byte_identical_to_legacy_shape() {
        let msgs = vec![c1_msg("user", Some("hi"))];
        let out = format_chatml(&msgs, Some("sys"), &[]);
        assert_eq!(
            out,
            "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn chatml_renders_assistant_tool_calls_and_tool_results() {
        let mut assistant = c1_msg("assistant", None);
        assistant.tool_calls = Some(
            r#"[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}}]"#
                .to_string(),
        );
        let mut tool = c1_msg("tool", Some("file body"));
        tool.tool_call_id = Some("c1".to_string());
        let out = format_chatml(&[assistant, tool], None, &[]);
        assert!(out.contains("<|im_start|>assistant\n<tool_call>"), "{out}");
        assert!(out.contains("\"name\":\"read_file\""), "{out}");
        assert!(out.contains("\"arguments\":{\"path\":\"a\"}"), "{out}");
        assert!(out.contains("</tool_call><|im_end|>"), "{out}");
        assert!(
            out.contains("<|im_start|>user\n<tool_response>\nfile body\n</tool_response><|im_end|>"),
            "{out}"
        );
    }


    /* Boot never initializes curl now, so an engine that never issued a
     * request tears down with no multi handle. This used to kick
     * curl_multi_socket_action(NULL) and die with SIGSEGV — nothing else
     * in the suite runs an engine's teardown on a fresh thread, so pin it
     * here: the abort walk is empty, the guard must return quietly. */
    #[test]
    fn abort_requests_without_curl_init_is_a_no_op() {
        // SAFETY: fresh test thread (G_ACTIVE empty, no multi); a null ctx
        // is never dereferenced on this path.
        unsafe { ai_abort_requests_for_ctx(ptr::null_mut()) };
    }

    /// The complete path reports the provider's OWN body. A provider
    /// error carried behind a 200 is a failure, a body with no completion
    /// is malformed, and a genuinely empty answer stays a success.
    #[test]
    fn completion_body_reports_the_provider_result() {
        let ok = br#"{"choices":[{"message":{"role":"assistant","content":"hello"}}],"usage":{"prompt_tokens":7,"completion_tokens":2}}"#;
        let p = parse_completion_body(Provider::OpenAi, ok).expect("valid body");
        assert_eq!(String::from_utf8_lossy(&p.text), "hello");
        assert_eq!(p.usage, Some((7, 2)));

        /* A tool-call turn: a null content is an empty answer, not a
         * failure — the tool calls ride alongside it. */
        let tool = br#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"t","arguments":"{}"}}]}}]}"#;
        let p = parse_completion_body(Provider::OpenAi, tool).expect("tool turn");
        assert!(p.text.is_empty(), "a tool turn has no visible text");

        /* A genuinely empty answer stays a success. */
        let empty = br#"{"choices":[{"message":{"role":"assistant","content":""}}]}"#;
        let p = parse_completion_body(Provider::OpenAi, empty).expect("empty answer");
        assert!(p.text.is_empty(), "an empty answer is not a failure");

        /* A provider error behind a 200 is a failure, never an empty
         * answer. */
        let err = br#"{"error":{"message":"upstream exploded","code":"server_error"}}"#;
        let f = parse_completion_body(Provider::OpenAi, err).expect_err("provider error");
        assert_eq!(f.code, E_AI_PROVIDER);
        assert!(f.message.contains("upstream exploded"), "{}", f.message);
        assert!(f.text().starts_with(E_AI_PROVIDER), "{}", f.text());

        /* A body that carries no completion is malformed. */
        let f = parse_completion_body(Provider::OpenAi, b"<html>502</html>").expect_err("not json");
        assert_eq!(f.code, E_AI_MALFORMED);
        let f = parse_completion_body(Provider::OpenAi, br#"{"id":"x"}"#).expect_err("no choices");
        assert_eq!(f.code, E_AI_MALFORMED);
        let f = parse_completion_body(Provider::OpenAi, b"").expect_err("empty body");
        assert_eq!(f.code, E_AI_MALFORMED);

        /* Anthropic: the text and thinking blocks are kept apart. */
        let an = br#"{"content":[{"type":"thinking","thinking":"hmm"},{"type":"text","text":"answer"}],"usage":{"input_tokens":5,"output_tokens":3}}"#;
        let p = parse_completion_body(Provider::Anthropic, an).expect("anthropic body");
        assert_eq!(String::from_utf8_lossy(&p.text), "answer");
        assert_eq!(String::from_utf8_lossy(&p.think), "hmm");
        assert_eq!(p.usage, Some((5, 3)));

        /* An Anthropic turn with only a tool_use block has no visible
         * text — still a success, never the tool input as the answer. */
        let an_tool = br#"{"content":[{"type":"tool_use","id":"t1","name":"read","input":{"path":"a"}}]}"#;
        let p = parse_completion_body(Provider::Anthropic, an_tool).expect("anthropic tool turn");
        assert!(p.text.is_empty(), "a tool turn has no visible text");

        /* An Anthropic-compatible server that answers with a bare
         * top-level `text` is still a completion. */
        let an_text = br#"{"text":"plain answer"}"#;
        let p = parse_completion_body(Provider::Anthropic, an_text).expect("anthropic text body");
        assert_eq!(String::from_utf8_lossy(&p.text), "plain answer");
    }

    /// A provider answer that contains an interior NUL must survive the
    /// trip into JS intact. The old path (CString::new + JS_NewString)
    /// dropped everything from the NUL on — and in the local completion
    /// path `unwrap_or_default()` replaced the WHOLE answer with an empty
    /// one, which is a fabricated completion.
    #[test]
    fn a_js_string_with_an_interior_nul_survives_the_round_trip() {
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let raw = b"before\0after";
            let v = qjs::JS_NewStringLen(ctx, raw.as_ptr() as *const c_char, raw.len());
            assert!(!qjs::is_exception(v), "the string must be built");
            let bytes = js_string_bytes(ctx, v).expect("the bytes must come back");
            assert_eq!(bytes, raw.to_vec(), "the interior NUL must survive");
            qjs::sofuu_js_free_value(ctx, v);
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    /// A model name is JSON-escaped on the wire: an unescaped quote made
    /// the request body malformed JSON, and an interior NUL made the whole
    /// body copy fail and turned the request into an EMPTY one.
    #[test]
    fn the_request_body_escapes_the_model_name() {
        let cfg = AiRequestConfig {
            model: Some("we\"ird\\model".to_string()),
            messages: vec![AiMessage {
                role: Some("user".to_string()),
                content: Some("hi".to_string()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let body = build_openai_body_v2(&cfg);
        let parsed: serde_json::Value =
            serde_json::from_str(&body).expect("the body must be valid JSON");
        assert_eq!(
            parsed.get("model").and_then(|m| m.as_str()),
            Some("we\"ird\\model"),
            "the model name must survive the wire unchanged"
        );
        assert_eq!(
            parsed
                .get("messages")
                .and_then(|m| m.as_array())
                .map(|a| a.len()),
            Some(1),
            "the message must survive the wire"
        );
    }

    /// A body that cannot be represented must FAIL, not become an empty
    /// body: an empty POST asks the provider to answer a request that was
    /// never described.
    #[test]
    fn a_representable_body_is_required() {
        assert!(
            request_body_cstring("{\"model\":\"m\"}".to_string()).is_ok(),
            "an ordinary body is representable"
        );
        let failure = request_body_cstring("{\"model\":\"a\u{0}b\"}".to_string())
            .expect_err("a NUL cannot be represented");
        assert_eq!(failure.code, E_AI_MALFORMED);
        assert!(failure.message.contains("NUL"), "{}", failure.message);
    }

    /// A provider error carried in the body is a provider failure even when
    /// the transport reported 200 — including on the surfaces that do not
    /// parse a completion (embeddings, audio).
    #[test]
    fn an_error_body_behind_a_200_is_a_provider_failure() {
        let failure = provider_error_in_body(br#"{"error":{"message":"quota exceeded"}}"#)
            .expect("the error body must be reported");
        assert_eq!(failure.code, E_AI_PROVIDER);
        assert!(failure.message.contains("quota exceeded"), "{}", failure.message);

        assert!(
            provider_error_in_body(br#"{"data":[{"embedding":[0.1]}]}"#).is_none(),
            "a normal body carries no provider error"
        );
        assert!(
            provider_error_in_body(b"not json at all").is_none(),
            "a body that is not JSON carries no provider error"
        );
    }

    /// The caller's sampling settings reach the in-process engine
    /// unchanged: temperature 0 is greedy decoding, not "unset".
    #[test]
    fn local_sampling_honours_an_explicit_zero_temperature() {
        let mut cfg = AiRequestConfig::default();
        assert_eq!(
            local_sampling(&cfg),
            (512usize, 0.7f32),
            "unset temperature uses the default"
        );
        cfg.temperature = 0.0;
        assert_eq!(
            local_sampling(&cfg),
            (512usize, 0.0f32),
            "temperature 0 is honoured"
        );
        cfg.temperature = 0.25;
        cfg.max_tokens = 64;
        assert_eq!(local_sampling(&cfg), (64usize, 0.25f32));
    }

    /// A local stream that ends without a completion signal is a LOST
    /// result: an unknown completion, never a silent success.
    #[cfg(feature = "infer")]
    #[test]
    fn local_stream_without_a_completion_signal_is_lost() {
        let mut o = LocalStreamOutcome::default();
        assert!(o.lost(), "a stream that never reported anything is lost");
        o.saw_terminal();
        assert!(!o.lost(), "a Done/Error is a real outcome");
        let mut o = LocalStreamOutcome::default();
        o.saw_abort();
        assert!(!o.lost(), "an abort is the caller's own decision");
    }

    /// A transcription body without a text field is a shape failure — it
    /// must never surface as the literal text "undefined". An EMPTY
    /// transcription is a real result and stays a success.
    #[test]
    fn transcript_body_must_carry_a_text_field() {
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null());

            let missing = extract_transcript(ctx, br#"{"foo":1}"#);
            assert!(
                qjs::is_undefined(missing),
                "a body without a text field is a shape failure"
            );

            let empty = extract_transcript(ctx, br#"{"text":""}"#);
            assert!(!qjs::is_undefined(empty), "an empty transcription is a real result");
            let t = qjs::sofuu_js_get_property_str(ctx, empty, c"text".as_ptr());
            let s = cstr_opt(ctx, t).unwrap_or_default();
            assert_eq!(s, "", "an empty transcription stays empty");
            qjs::sofuu_js_free_value(ctx, t);
            qjs::sofuu_js_free_value(ctx, empty);

            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    /// A tool spec is read in the runtime's flat shape AND in the OpenAI
    /// wire shape. A spec with no usable name is REFUSED: sending it would
    /// ask the provider to call a function literally named "undefined".
    #[test]
    fn tool_specs_accept_the_openai_shape_and_refuse_nameless_specs() {
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null());

            /* The OpenAI wire shape: {type:"function", function:{name, ...}}. */
            let fn_obj = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(
                ctx,
                fn_obj,
                c"name".as_ptr(),
                qjs::JS_NewString(ctx, c"probe_tool".as_ptr()),
            );
            qjs::JS_SetPropertyStr(
                ctx,
                fn_obj,
                c"description".as_ptr(),
                qjs::JS_NewString(ctx, c"a probe".as_ptr()),
            );
            let nested = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(
                ctx,
                nested,
                c"type".as_ptr(),
                qjs::JS_NewString(ctx, c"function".as_ptr()),
            );
            qjs::JS_SetPropertyStr(ctx, nested, c"function".as_ptr(), fn_obj);

            let tools = qjs::JS_NewArray(ctx);
            qjs::JS_SetPropertyUint32(ctx, tools, 0, nested);
            let req = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(ctx, req, c"tools".as_ptr(), tools);
            /* The config also needs a message (or a prompt). */
            let msg = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(
                ctx,
                msg,
                c"role".as_ptr(),
                qjs::JS_NewString(ctx, c"user".as_ptr()),
            );
            qjs::JS_SetPropertyStr(
                ctx,
                msg,
                c"content".as_ptr(),
                qjs::JS_NewString(ctx, c"hi".as_ptr()),
            );
            let msgs = qjs::JS_NewArray(ctx);
            qjs::JS_SetPropertyUint32(ctx, msgs, 0, msg);
            qjs::JS_SetPropertyStr(ctx, req, c"messages".as_ptr(), msgs);

            let argv = [req];
            let cfg = parse_ai_args(ctx, 1, argv.as_ptr(), false).expect("parsed");
            assert_eq!(cfg.tools.len(), 1);
            assert_eq!(
                cfg.tools[0].name.as_deref(),
                Some("probe_tool"),
                "the OpenAI shape is read"
            );
            assert_eq!(cfg.tools[0].description.as_deref(), Some("a probe"));

            /* A spec with no name is refused, not sent as "undefined". */
            let bad = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(
                ctx,
                bad,
                c"description".as_ptr(),
                qjs::JS_NewString(ctx, c"nameless".as_ptr()),
            );
            let tools2 = qjs::JS_NewArray(ctx);
            qjs::JS_SetPropertyUint32(ctx, tools2, 0, bad);
            let req2 = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(ctx, req2, c"tools".as_ptr(), tools2);
            let msg2 = qjs::JS_NewObject(ctx);
            qjs::JS_SetPropertyStr(
                ctx,
                msg2,
                c"role".as_ptr(),
                qjs::JS_NewString(ctx, c"user".as_ptr()),
            );
            qjs::JS_SetPropertyStr(
                ctx,
                msg2,
                c"content".as_ptr(),
                qjs::JS_NewString(ctx, c"hi".as_ptr()),
            );
            let msgs2 = qjs::JS_NewArray(ctx);
            qjs::JS_SetPropertyUint32(ctx, msgs2, 0, msg2);
            qjs::JS_SetPropertyStr(ctx, req2, c"messages".as_ptr(), msgs2);
            let argv2 = [req2];
            assert!(
                parse_ai_args(ctx, 1, argv2.as_ptr(), false).is_err(),
                "a tool spec with no name is refused"
            );
            /* The thrown TypeError is the caller's actionable error. */
            let exc = qjs::sofuu_js_get_exception(ctx);
            assert!(!qjs::is_undefined(exc), "the refusal carries a message");
            qjs::sofuu_js_free_value(ctx, exc);

            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    #[test]
    fn unload_model_is_idempotent_and_path_scoped() {
        // An empty registry reports zero releases rather than underflowing;
        // unloading an unknown path is a no-op. These are the contract the
        // MS1.4 JS binding (`sofuu.ai.unloadModel`) exposes.
        assert_eq!(unload_model(None), 0);
        assert_eq!(unload_model(Some("/nonexistent/never-loaded.gguf")), 0);
        #[cfg(feature = "infer")]
        assert_eq!(model_cache_max(), model_cache_max().max(1));
    }

    #[cfg(feature = "infer")]
    #[test]
    fn lock_free_local_abort_tokens_cancel_and_release() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let flag = Arc::new(AtomicBool::new(false));
        let sid = 918_273_645_i64;
        let slot = local_abort_register(sid, &flag);
        assert!(slot < LOCAL_ABORT_SLOTS);
        local_abort_set(sid);
        assert!(flag.load(Ordering::SeqCst));
        flag.store(false, Ordering::SeqCst);
        local_abort_set(-1);
        assert!(flag.load(Ordering::SeqCst));
        local_abort_unregister(slot, sid);
        flag.store(false, Ordering::SeqCst);
        local_abort_set(sid);
        assert!(!flag.load(Ordering::SeqCst), "unregistered token is not cancelled");
        let flag2 = Arc::new(AtomicBool::new(false));
        let sid2 = sid + 1;
        let slot2 = local_abort_register(sid2, &flag2);
        let t = std::thread::spawn(move || {
            for _ in 0..2000 {
                local_abort_set(sid2);
            }
        });
        local_abort_unregister(slot2, sid2);
        t.join().unwrap();
    }
