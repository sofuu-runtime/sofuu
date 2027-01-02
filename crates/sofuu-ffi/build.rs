// build.rs — compiles the Sofuu C core (QuickJS + src/*.c + libuv + curl)
// into static libraries that the Rust binary links against.
//
// This is Phase 0: we compile the *same* C sources the Makefile uses, so the
// Rust entrypoint is a drop-in for the C main(). The C sources stay the
// source of truth until each subsystem is ported to Rust (see ROADMAP Track D).

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = root.parent().unwrap().parent().unwrap(); // crates/sofuu-ffi -> repo root
    let deps = root.join("deps");
    let src = root.join("src");

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let is_msvc = target_env == "msvc";
    let is_windows = target_os == "windows";

    // ── QTSQ codec (open source, Apache-2.0 — separate checkout) ─
    // Session data persists as .qtsq files, so the default build links the
    // QTSQ static lib. Point at a different checkout with SOFUU_QTSQ_DIR.
    // POSIX builds link the Makefile product libqtsq.a; Windows links the
    // MSVC port built by <checkout>/windows/CMakeLists.txt — a SINGLE
    // archive (qtsq.lib) that bakes in the qtc compressor, the crypto
    // suite, and the windows/shim POSIX-compat layer. SOFUU_QTSQ_LIB
    // overrides the archive path.
    // P2-21 (AUDIT-2026-09-01): no developer-machine absolute path as the
    // default (it leaked a private checkout name in a public repo and
    // broke every other machine anyway). SOFUU_QTSQ_DIR is REQUIRED when
    // the QTSQ feature is enabled; without the env var the build proceeds
    // as the no-QTSQ codec-less shape exactly like a missing checkout.
    // The `no-qtsq` marker (repo-wide convention — scripts/dist/ios.sh): a
    // SOFUU_QTSQ_DIR whose basename is `no-qtsq` is an EXPLICIT codec-less
    // build; the marker directory is deliberately empty and the dev-box
    // fallback below must never fire behind it. That fallback resolves
    // against $HOME (P2-21: never a hardcoded user path in the build).
    let qtsq_explicit = env::var("SOFUU_QTSQ_DIR").ok().map(PathBuf::from);
    let no_qtsq_marker = qtsq_explicit
        .as_ref()
        .and_then(|p| p.file_name().map(|n| n == "no-qtsq"))
        .unwrap_or(false);
    let qtsq_dir = if no_qtsq_marker {
        qtsq_explicit.clone()
    } else {
        qtsq_explicit.or_else(|| {
            let home = env::var("HOME").ok()?;
            let candidate = PathBuf::from(home).join("projects").join("black-hole-disk");
            if candidate.join("libqtsq.a").exists() {
                Some(candidate)
            } else {
                None
            }
        })
    };
    let (qtsq_lib, qtsq_search_dir) = match &qtsq_dir {
        Some(dir) if is_windows => {
            let lib = env::var("SOFUU_QTSQ_LIB")
                .map(PathBuf::from)
                .unwrap_or_else(|_| dir.join("windows/build-win64/Release/qtsq.lib"));
            let search = lib.parent().map(Path::to_path_buf).unwrap_or_else(|| dir.clone());
            (lib, search)
        }
        Some(dir) => (dir.join("libqtsq.a"), dir.clone()),
        /* No SOFUU_QTSQ_DIR: the build proceeds as the documented
         * codec-less shape (has_qtsq = false). */
        None => (PathBuf::new(), PathBuf::new()),
    };
    // has_qtsq can only be true when qtsq_dir is Some — the gated blocks
    // below unwrap on exactly that invariant. The no-qtsq marker forces it
    // false even if a stale archive appears inside the marker directory.
    let has_qtsq = !no_qtsq_marker && qtsq_dir.is_some() && qtsq_lib.exists();
    // B7 (ROADMAP-BRAIN-CMA): watch the probed paths on EVERY outcome —
    // emitting them only on success let a failed probe cache forever (the
    // codec owner rebuilds libqtsq.a, cargo never re-probes, and the build
    // stays silently memory-less until a manual `touch build.rs`).
    if let Some(dir) = &qtsq_dir {
        println!("cargo:rerun-if-changed={}", qtsq_lib.display());
        println!("cargo:rerun-if-changed={}", dir.join("include/qtsq_format.h").display());
        println!("cargo:rerun-if-changed={}", dir.join("include/qtsq.h").display());
    }

    // ── Compiler flags ──────────────────────────────────────────
    // M10: the only C left in this build is the engine layer itself —
    // QuickJS, the SIMD kernels, and the vendored http-parser. Every
    // src/*.c glue file is retired (see the source list below). The
    // pre-M10 defines (SOFUU_MEMORY / SOFUU_RUST_CORE / SOFUU_QTSQ_PRESENT)
    // existed for engine.c / ffi_shim.c and are gone with them; the Rust
    // side carries the same facts via cargo cfgs (has_qtsq).
    let mut cc = cc::Build::new();
    cc.opt_level_str("z")
        .warnings(false)
        .include(deps.join("quickjs"))
        .include(deps.join("libuv").join("include"))
        .include(&src)
        .include(src.join("simd"))
        .include(deps.join("http-parser"))
        .define("_GNU_SOURCE", None)
        .define("CONFIG_VERSION", "\"2024-01-13\"")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-sign-compare")
        .flag_if_supported("-Wno-cast-function-type")
        /* U1 size: one section per function lets ld64/ld.lld drop the parts
         * of QuickJS the release CLI never calls. -Oz is the same trade the
         * inference kernels already make on the Linux artifact. */
        .flag_if_supported("-ffunction-sections")
        .flag_if_supported("-fdata-sections")
        .flag_if_supported("-fno-asynchronous-unwind-tables")
        .flag_if_supported("-fno-unwind-tables");

    // MSVC: the vendored C uses POSIX headers QuickJS's own _WIN32 branches
    // don't fully cover (unistd.h, sys/time.h, dirent.h). A compat include
    // dir provides them; only visible to cl.exe, gcc/clang never see it.
    if is_msvc {
        cc.include(deps.join("quickjs/msvc-compat"));
    }

    // SIMD: pick the right kernel for the host arch.
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_arch == "aarch64" {
        cc.flag_if_supported("-march=armv8-a");
    } else if target_arch == "x86_64" {
        cc.flag_if_supported("-mavx2");
        cc.flag_if_supported("-mfma");
    }

    // ── QuickJS sources ─────────────────────────────────────────
    cc.file(deps.join("quickjs/quickjs.c"));
    cc.file(deps.join("quickjs/quickjs-libc.c"));
    cc.file(deps.join("quickjs/libregexp.c"));
    cc.file(deps.join("quickjs/libunicode.c"));
    cc.file(deps.join("quickjs/cutils.c"));
    cc.file(deps.join("quickjs/libbf.c"));

    // ── Runtime C sources ───────────────────────────────────────
    // M10: only the SIMD kernels remain. The
    // whole glue layer is retired — sofuu.c/engine.c/repl.c/ffi_shim.c
    // (M10) → crates/sofuu-core/src/rt/engine.rs, io/tui.c (M10) →
    // rt/tui.rs, all io/modules/http/mcp/npm/memory shells in M1–M9 →
    // their rt/*.rs twins. main.c is NOT (and never was) compiled here —
    // the Rust binary provides main().
    let sofuu_sources = [
        "simd/neon.c", // both compiled; each self-guards with #ifdef
        "simd/avx.c",
    ];
    for s in &sofuu_sources {
        cc.file(src.join(s));
    }

    // ── Build static libsofuu_core.a ────────────────────────────
    cc.compile("sofuu_core");
    println!("cargo:rustc-link-search=native={}", out_dir.display());

    // ── Kaze embedded engine (pure Kaze-in-C + C99 VM) ──────────
    // The compiler, VM and runtime are one library shared with the standalone
    // `kaze` CLI. No Rust code is inside it: build.rs only invokes the system
    // C compiler, exactly as it does for QuickJS. KAZE_EMBEDDED suppresses the
    // emitted compiler's process exits.
    let kaze_dir = deps.join("kaze");
    let mut kaze = cc::Build::new();
    kaze.opt_level_str("z")
        .warnings(false)
        .include(&kaze_dir)
        .define("KAZE_EMBEDDED", None)
        // glibc hides POSIX declarations (fileno) under strict -std=c99;
        // the generated runtime uses fileno(stdin) for piped stdin.
        .define("_POSIX_C_SOURCE", "200809L")
        .flag_if_supported("-std=c99")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-unused-function")
        /* U1 size: Kaze's generated compiler is the largest single archive in
         * the CLI. -Oz plus per-function sections keeps the embed API and the
         * VM reachable and lets the linker drop the self-hosted compiler's
         * unused CLI/IO helpers. */
        .flag_if_supported("-ffunction-sections")
        .flag_if_supported("-fdata-sections")
        .flag_if_supported("-fno-asynchronous-unwind-tables")
        .flag_if_supported("-fno-unwind-tables");
    for source in ["kaze_rt.c", "kaze_vm.c", "kaze_embed.c"] {
        let path = kaze_dir.join(source);
        kaze.file(&path);
        println!("cargo:rerun-if-changed={}", path.display());
    }
    for header in ["kaze_rt.h", "kaze_vm.h", "kaze_embed.h"] {
        println!("cargo:rerun-if-changed={}", kaze_dir.join(header).display());
    }
    kaze.compile("sofuu_kaze");

    // ── Inference C++ Microkernels ──────────────────────────────
    // Hot SIMD GEMV kernels (Q4_0, Q8_0, F16, F32, RMSNorm, RoPE, SwiGLU)
    // compiled with full C++ optimization (-O3, -ffast-math) where C++
    // intrinsics and auto-vectorization beat Rust abstractions.
    //
    // SOFUU_KERNEL_OPT exists because -O3 is not free: on the Linux static
    // artifact the whole binary has 11,856 B of headroom against the cap in
    // RULES.md §3.1, and per-function inlining is what -O3 spends it on.
    // Default stays 3 so nothing changes for anyone who does not ask.
    // Numeric levels go through cc-rs; "z" and "s" are passed straight to the
    // compiler, which is what makes them reachable at all: -Oz on this file is
    // a 11x smaller object (3,293,432 -> 294,600 B) and is the difference
    // between fitting the Linux artifact under the cap and not.
    let cpp_opt = std::env::var("SOFUU_KERNEL_OPT").unwrap_or_else(|_| "3".to_string());
    println!("cargo:rerun-if-env-changed=SOFUU_KERNEL_OPT");
    let mut cpp = cc::Build::new();
    cpp.cpp(true)
        .std("c++17")
        .warnings(false)
        .include(&src)
        .include(src.join("simd"))
        .include(&out_dir) // generated kernels_metal.h (below)
        .file(src.join("simd/infer_kernels.cpp"));
    match cpp_opt.parse::<u32>() {
        Ok(n) => {
            cpp.opt_level(n);
        }
        Err(_) => {
            cpp.opt_level(0);
            cpp.flag(format!("-O{cpp_opt}"));
        }
    }

    if target_arch == "aarch64" {
        // +fp16 is what defines __ARM_FEATURE_FP16_VECTOR_ARITHMETIC, and that
        // macro gates the f16 KV attention kernels (vcvt_f32_f16 loads,
        // sofuu_batched_attention_ext_k16 et al). armv8.2-a+dotprod alone
        // leaves it undefined, so those kernels silently compiled to their
        // scalar conversions — caught on Pi 5 by the quant.rs f16-vs-f32
        // parity test. Every core that has dotprod (A55/A75/A76/A77/A78,
        // Apple M-series) also has fullfp16, so this adds no hardware
        // requirement beyond the one the kernels already imply.
        //
        // Exactly ONE -march: a later -march replaces the target feature set
        // instead of merging with the earlier one, so appending a baseline
        // flag here would quietly drop fp16/dotprod again. Probe with a
        // throwaway Build so the probed flag cannot leak into the real one.
        const FP16_MARCH: &str = "-march=armv8.2-a+fp16+dotprod";
        let mut probe = cc::Build::new();
        probe.cpp(true).warnings(false);
        let fp16_ok = probe.is_flag_supported(FP16_MARCH).unwrap_or(false);
        cpp.flag(if fp16_ok { FP16_MARCH } else { "-march=armv8.2-a+dotprod" });
    } else if target_arch == "x86_64" {
        cpp.flag_if_supported("-mavx2");
        cpp.flag_if_supported("-mfma");
    }

    // ── Metal shader source: ONE copy, generated ────────────────
    // src/metal/kernels.metal is the canonical shader text. It is also what
    // scripts/dist/ios.sh compiles into the shipped default.metallib, and
    // this generated header is what metal_engine.mm compiles at RUNTIME when
    // no bundled library is found — so the two paths cannot disagree.
    //
    // They already had, silently: the .mm carried its own copy of the
    // source that had grown two kernels (gemv_mlx4_affine_f16/_bf16) the
    // file never got, so a metallib built from the file would have shipped
    // missing exactly the pipelines the engine loads. Generating the header
    // removes the second copy rather than trying to keep it in sync.
    //
    // AUDIT-2026-10-31 P1-8: the header carries the source GZIPPED. As a raw
    // C string literal it was 403,186 B of the binary — the largest single
    // .rodata item — for text only read on the runtime-compile fallback.
    // gzip-9 is 71,519 B, and metal_engine.mm inflates it back there (zlib,
    // one pass; SOFUU_METAL_MSL_LEN is the exact output size). The .metal
    // file stays the single source of truth: the compression happens here.
    let metal_src_path = src.join("metal/kernels.metal");
    println!("cargo:rerun-if-changed={}", metal_src_path.display());
    let metal_src = std::fs::read_to_string(&metal_src_path)
        .expect("src/metal/kernels.metal must exist — it is the Metal shader source");
    let metal_gz = {
        use std::io::Write as _;
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        enc.write_all(metal_src.as_bytes())
            .expect("gzip src/metal/kernels.metal");
        enc.finish().expect("finish gzip src/metal/kernels.metal")
    };
    let mut header = String::with_capacity(metal_gz.len() * 6 + 512);
    header.push_str(
        "// GENERATED by crates/sofuu-ffi/build.rs from src/metal/kernels.metal.\n\
         // Do not edit — edit the .metal file.\n\
         //\n\
         // AUDIT-2026-10-31 P1-8: gzip(DEFLATE) of the canonical MSL source.\n\
         // metal_engine.mm inflates it with zlib (windowBits 15+16) on the\n\
         // runtime-compile fallback; SOFUU_METAL_MSL_LEN is the exact size.\n\
         #pragma once\n",
    );
    header.push_str(&format!(
        "static const unsigned long SOFUU_METAL_MSL_LEN = {};\n\
         static const unsigned long SOFUU_METAL_MSL_GZ_LEN = {};\n\
         static const unsigned char SOFUU_METAL_MSL_GZ[] = {{\n",
        metal_src.len(),
        metal_gz.len()
    ));
    for chunk in metal_gz.chunks(20) {
        for b in chunk {
            header.push_str(&format!("0x{b:02x},"));
        }
        header.push('\n');
    }
    header.push_str("};\n");
    std::fs::write(out_dir.join("kernels_metal.h"), header)
        .expect("failed to write generated kernels_metal.h");

    // ── CUDA driver loader (PLAN-GPU-CUDA C0) ──────────────────
    // The loader opens libcuda.so.1 with dlopen() at RUNTIME; there is no
    // CUDA toolkit, header, or link-time dependency anywhere in this build.
    // The PTX module is embedded by sofuu-core (Rust + flate2), not here, so
    // this block adds no .rodata and no zlib dependency (musl cross builds
    // have no system libz). On macOS the object is compiled for the loader
    // tests but a release binary references no symbol from it, so it is not
    // linked and the 5.5 MiB budget is unchanged.
    if target_os == "linux" || target_os == "macos" {
        let cuda_loader = src.join("cuda/cuda_loader.c");
        println!("cargo:rerun-if-changed={}", cuda_loader.display());
        if cuda_loader.exists() {
            let mut cuda = cc::Build::new();
            cuda.opt_level(2)
                .warnings(false)
                .include(src.join("cuda"))
                .file(&cuda_loader);
            cuda.compile("sofuu_cuda_loader");
        }
    }

    // The Metal engine compiles for iOS as well as macOS (PLAN-EMBED-SDK
    // E3): the iOS xcframework slices used to contain no Metal code at all,
    // so an iPhone ran the CPU path no matter what the model config asked
    // for. Both device (aarch64-apple-ios) and simulator
    // (aarch64-apple-ios-sim) report CARGO_CFG_TARGET_OS=iOS.
    if target_os == "macos" || target_os == "ios" {
        cpp.file(src.join("metal/metal_engine.mm"));
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        // AUDIT-2026-10-31 P1-8: metal_engine.mm inflates the gzipped kernel
        // source with zlib. libz is a system library on every Apple platform
        // (and is already on the link line transitively via libcurl), so this
        // adds no shipped dependency — but the symbol reference needs the
        // explicit -lz.
        println!("cargo:rustc-link-lib=z");
    }

    cpp.compile("sofuu_infer_cpp");

    // ── Link the C runtime's dependencies ───────────────────────
    // libuv: prebuilt at deps/libuv/build/libuv.a (host), or a custom
    // directory via SOFUU_UV_DIR (scripts/cross builds into
    // deps/libuv/build-linux-<arch>; Windows CI points it at the
    // cmake build dir containing uv_a.lib).
    let uv_lib = match env::var("SOFUU_UV_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => root.join("deps/libuv/build"),
    };
    let uv_src = root.join("deps/libuv");
    if !uv_lib.join("libuv.a").exists()
        && !uv_lib.join("uv_a.lib").exists()
        && !uv_lib.join("libuv_a.a").exists()
        && uv_src.join("CMakeLists.txt").exists()
    {
        println!("cargo:warning=libuv not found in {}. Attempting automatic cmake build...", uv_lib.display());
        let _ = std::fs::create_dir_all(&uv_lib);
        let configure = std::process::Command::new("cmake")
            .arg("-S")
            .arg(&uv_src)
            .arg("-B")
            .arg(&uv_lib)
            .arg("-DBUILD_TESTING=OFF")
            .arg("-DBUILD_SHARED_LIBS=OFF")
            .arg("-DCMAKE_POSITION_INDEPENDENT_CODE=ON")
            .status();
        if let Ok(c_status) = configure {
            if c_status.success() {
                let _ = std::process::Command::new("cmake")
                    .arg("--build")
                    .arg(&uv_lib)
                    .arg("--config")
                    .arg("Release")
                    .arg("--parallel")
                    .status();
            }
        }
    }
    if is_windows {
        // MSVC does no lib-prefixing and the CMake MSVC build produces
        // uv_a.lib (BUILD_SHARED_LIBS=OFF), not libuv.a. The zig/mingw
        // cross build (scripts/cross/build_windows_x86_64.sh) produces
        // the same `uv_a` target as a unix-style archive: libuv_a.a.
        let candidates: &[(&str, &str)] = if is_msvc {
            &[("uv_a.lib", "uv_a")]
        } else {
            &[
                ("libuv_a.a", "uv_a"),
                ("uv_a.a", "uv_a"),
                ("libuv.a", "uv"),
            ]
        };
        if let Some((_file, link)) = candidates
            .iter()
            .find(|(f, _)| uv_lib.join(f).exists())
        {
            println!("cargo:rustc-link-search=native={}", uv_lib.display());
            println!("cargo:rustc-link-lib=static={link}");
        } else {
            panic!(
                "libuv not built for the Windows target: {} (no {} found). \
                 Build it first (deps/libuv: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
                 -DBUILD_SHARED_LIBS=OFF && cmake --build build --config Release) \
                 or point SOFUU_UV_DIR at the directory holding it.",
                uv_lib.display(),
                if is_msvc { "uv_a.lib" } else { "libuv_a.a" }
            );
        }
    } else if uv_lib.join("libuv.a").exists() {
        println!("cargo:rustc-link-search=native={}", uv_lib.display());
        println!("cargo:rustc-link-lib=static=uv");
    } else {
        // Not prebuilt — tell the user to build it.
        panic!(
            "libuv not built: {}. Build it first \
             (deps/libuv: cmake -S . -B build && cmake --build build).",
            uv_lib.display()
        );
    }

    // curl: system lib on macOS (dynamic); the cross scripts build a
    // static, TLS-free libcurl at dist/libcurl-<target> and point here
    // with SOFUU_CURL_STATIC_DIR. On Windows the vcpkg static-MD triplet
    // (curl[schannel]) produces libcurl.lib — CI exports
    // VCPKG_INSTALLATION_ROOT and we probe it automatically.
    if cfg!(feature = "tls-openssl") {
        let dir = env::var_os("SOFUU_CURL_OPENSSL_LIB_DIR")
            .map(PathBuf::from)
            .expect("tls-openssl requires SOFUU_CURL_OPENSSL_LIB_DIR containing an OpenSSL-backed libcurl");
        let name = match target_os.as_str() {
            "macos" => "libcurl.dylib",
            "linux" => "libcurl.so",
            _ => panic!("tls-openssl supports macOS and Linux"),
        };
        assert!(dir.join(name).is_file(), "tls-openssl could not find {name} in {}", dir.display());
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=dylib=curl");
    } else if is_windows {
        let mut linked = false;
        let probe = |dir: PathBuf, label: &str| {
            for name in ["libcurl.lib", "curl.lib", "libcurl.a"] {
                if dir.join(name).exists() {
                    println!("cargo:rustc-link-search=native={}", dir.display());
                    if name == "libcurl.a" {
                        // zig/mingw cross build (scripts/cross/
                        // build_windows_x86_64.sh) produces a unix-style
                        // static archive — link it as -lstatic=curl.
                        println!("cargo:rustc-link-lib=static=curl");
                    } else {
                        // MSVC: pass the import/static lib name verbatim.
                        let stem = name.trim_end_matches(".lib");
                        println!("cargo:rustc-link-lib={}", stem);
                    }
                    return true;
                }
            }
            eprintln!("curl: no libcurl.lib/libcurl.a in {} ({})", dir.display(), label);
            false
        };
        if let Ok(dir) = env::var("SOFUU_CURL_STATIC_DIR") {
            linked = probe(PathBuf::from(dir), "SOFUU_CURL_STATIC_DIR");
        }
        if !linked {
            if let Ok(vcpkg) = env::var("VCPKG_INSTALLATION_ROOT") {
                linked = probe(
                    PathBuf::from(vcpkg)
                        .join("installed")
                        .join("x64-windows-static-md")
                        .join("lib"),
                    "vcpkg x64-windows-static-md",
                );
            }
        }
        if !linked {
            panic!(
                "curl not found for Windows: install vcpkg curl[schannel] \
                 (triplet x64-windows-static-md) for MSVC, or point \
                 SOFUU_CURL_STATIC_DIR at a directory containing libcurl.lib \
                 (MSVC) or libcurl.a (zig/mingw cross)."
            );
        }
    } else {
        match env::var("SOFUU_CURL_STATIC_DIR") {
            Ok(dir) => {
                println!("cargo:rustc-link-search=native={}", dir);
                println!("cargo:rustc-link-lib=static=curl");
            }
            Err(_) => println!("cargo:rustc-link-lib=curl"),
        }
        // Android has no libpthread — pthread lives in libc there (and the
        // NDK's sysroot has no libpthread.so to satisfy -lpthread).
        if target_os != "android" {
            println!("cargo:rustc-link-lib=pthread");
        }
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=dl");
    }

    if is_windows {
        // Winsock + the Win32 APIs libuv/quickjs-libc/curl[schannel] pull in.
        println!("cargo:rustc-link-lib=ws2_32");
        println!("cargo:rustc-link-lib=advapi32");
        println!("cargo:rustc-link-lib=iphlpapi");
        println!("cargo:rustc-link-lib=psapi");
        println!("cargo:rustc-link-lib=userenv");
        println!("cargo:rustc-link-lib=user32");
        println!("cargo:rustc-link-lib=dbghelp");
        println!("cargo:rustc-link-lib=shell32");
        println!("cargo:rustc-link-lib=ole32");
        println!("cargo:rustc-link-lib=oleaut32");
        println!("cargo:rustc-link-lib=uuid");
        println!("cargo:rustc-link-lib=crypt32");
        println!("cargo:rustc-link-lib=secur32");
        println!("cargo:rustc-link-lib=ncrypt");
        println!("cargo:rustc-link-lib=bcrypt");
        println!("cargo:rustc-link-lib=normaliz");
        println!("cargo:rustc-link-lib=dnsapi");
    }

    // ── QTSQ static lib (session store + memory integration) ─────
    // Separate open-source checkout (Apache-2.0). CI and third-party builds
    // don't have it:
    // degrade gracefully (no session store / memory persistence) instead of
    // failing the build. Set SOFUU_QTSQ_DIR to a checkout to enable it.
    // Declared unconditionally so the cfg name is always known to rustc —
    // otherwise no-QTSQ builds warn unexpected_cfgs on every #[cfg(has_qtsq)].
    println!("cargo:rustc-check-cfg=cfg(has_qtsq)");
    println!("cargo:rustc-check-cfg=cfg(has_sqlite)");
    println!("cargo:rerun-if-env-changed=SOFUU_NO_SQLITE");
    println!("cargo:rerun-if-env-changed=SOFUU_SQLITE_LIB_DIR");
    if has_qtsq {
        let qtsq_dir = qtsq_dir.as_deref().expect("has_qtsq implies SOFUU_QTSQ_DIR");

        // ── Sofuu QTSQ Columnar Table Subsystem ──────────────────
        // Compile BEFORE linking qtsq/qtc so that table -> qtsq -> qtc
        // dependency order is preserved for static linkers (ld.lld).
        let table_c = root.join("crates/sofuu-ffi/include/sofuu_qtsq_table.c");
        if table_c.exists() {
            let mut table_cc = cc::Build::new();
            table_cc
                .opt_level(2)
                .warnings(false)
                .include(root.join("crates/sofuu-ffi/include"))
                .include(qtsq_dir.join("include"))
                .include(qtsq_dir.join("compressor/include"))
                .file(&table_c);
            if is_windows {
                let win_shim = qtsq_dir.join("windows/shim");
                let compat_h = win_shim.join("qtsq_win_compat.h");
                if compat_h.exists() {
                    table_cc.include(&win_shim);
                    if is_msvc {
                        table_cc.flag(format!("/FI{}", compat_h.display()));
                    } else {
                        table_cc.flag("-include").flag(compat_h);
                    }
                }
            }
            table_cc.compile("sofuu_qtsq_table");
            println!("cargo:rerun-if-changed={}", table_c.display());
            println!(
                "cargo:rerun-if-changed={}",
                root.join("crates/sofuu-ffi/include/sofuu_qtsq_table.h").display()
            );
        }

        println!("cargo:rustc-link-search=native={}", qtsq_search_dir.display());
        println!("cargo:rustc-link-lib=static=qtsq");
        // The POSIX Makefile product is TWO archives: libqtsq.a references
        // the qtc compression core (qtc_decompress_*) that lives in its own
        // archive — link it AFTER qtsq so the static resolver sees the
        // definitions. The Windows CMake build bakes qtc INTO the single
        // qtsq.lib (windows/CMakeLists.txt), so there's no second archive.
        if !is_windows {
            let qtc_lib = qtsq_dir.join("compressor/libqtc.a");
            if qtc_lib.exists() {
                println!(
                    "cargo:rustc-link-search=native={}",
                    qtsq_dir.join("compressor").display()
                );
                println!("cargo:rustc-link-lib=static=qtc");
                println!("cargo:rerun-if-changed={}", qtc_lib.display());
            }
        }
        // zlib: POSIX resolves -lz from the system toolchain. Windows has no
        // system zlib — probe the same vcpkg triplet the curl block uses
        // (the CMake port's find_package(ZLIB) satisfies it the same way),
        // with SOFUU_ZLIB_DIR as the manual override. bcrypt/advapi32 (the
        // two qtsq crypto providers) are already linked by the Windows
        // system-lib block above.
        if is_windows {
            let mut linked = false;
            let probe = |dir: PathBuf, label: &str| {
                if dir.join("zlib.lib").exists() {
                    println!("cargo:rustc-link-search=native={}", dir.display());
                    println!("cargo:rustc-link-lib=zlib");
                    true
                } else {
                    eprintln!("qtsq: no zlib.lib in {} ({})", dir.display(), label);
                    false
                }
            };
            if let Ok(dir) = env::var("SOFUU_ZLIB_DIR") {
                linked = probe(PathBuf::from(dir), "SOFUU_ZLIB_DIR");
            }
            if !linked {
                if let Ok(vcpkg) = env::var("VCPKG_INSTALLATION_ROOT") {
                    linked = probe(
                        PathBuf::from(vcpkg)
                            .join("installed")
                            .join("x64-windows-static-md")
                            .join("lib"),
                        "vcpkg x64-windows-static-md",
                    );
                }
            }
            if !linked {
                panic!(
                    "zlib not found for the QTSQ MSVC port: install vcpkg zlib \
                     (triplet x64-windows-static-md) or point SOFUU_ZLIB_DIR at \
                     a directory containing zlib.lib."
                );
            }
        } else if let Ok(dir) = env::var("SOFUU_ZLIB_DIR") {
            // Cross builds (static musl, zig toolchain) have no system
            // zlib: scripts/cross/build_qtsq_cross.sh vendors libz.a into
            // the per-target dist dir and points here.
            println!("cargo:rustc-link-search=native={}", dir);
            println!("cargo:rustc-link-lib=static=z");
        } else {
            println!("cargo:rustc-link-lib=z");
        }
        // has_qtsq check-cfg is declared unconditionally above (:259) — this
        // branch only adds the cfg itself. (A second rustc-check-cfg here was
        // a duplicate, removed per AUDIT-2026-09-07 ffi-4.)
        println!("cargo:rustc-cfg=has_qtsq");
    } else if no_qtsq_marker {
        // Explicit codec-less build (dist/no-qtsq marker): proceed without
        // the codec. iOS SDK packs ship this shape by design.
        println!("cargo:warning=sofuu-ffi: codec-less build (SOFUU_QTSQ_DIR is the no-qtsq marker)");
    } else if qtsq_dir.is_some() {
        panic!(
            "QTSQ static lib not found at {} — QTSQ is a mandatory core component of Sofuu. \
             Point SOFUU_QTSQ_DIR at a built QTSQ checkout (SOFUU_QTSQ_LIB overrides the lib path); \
             CONTRIBUTING.md \"Building & Testing Locally\" lists what building that checkout needs.",
            qtsq_lib.display()
        );
    } else {
        panic!(
            "SOFUU_QTSQ_DIR not set — QTSQ is a mandatory core component of Sofuu. \
             Set it to a built QTSQ checkout; CONTRIBUTING.md \"Building & Testing Locally\" \
             lists the rest of the prerequisites (zlib headers for QTSQ, libcurl/libssl for the link)."
        );
    }

    // macOS: curl may need these extra frameworks. The QTSQ static lib also
    // embeds ObjC++/Metal/CoreBluetooth surfaces, so we add those too.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-lib=framework=Security");
        println!("cargo:rustc-link-lib=framework=CoreFoundation");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreBluetooth");
        println!("cargo:rustc-link-lib=framework=AudioToolbox");
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=objc");
        // H-05 (AUDIT-2026-10-29): this used to link the build machine's
        // Homebrew /usr/local libopus dynamically, so a user Mac without opus
        // installed died at launch with a dyld error — the opposite of the
        // standalone claim in README.md. Never add a dynamic link from a host
        // library path. If a link is genuinely required (debug/test links pull
        // the QTSQ audio objects through LTO), it is opt-in via
        // SOFUU_LINK_OPUS=1 and must resolve to a static archive.
        if env::var("SOFUU_LINK_OPUS").as_deref() == Ok("1") {
            println!("cargo:rustc-link-lib=static=opus");
        }
    }
    println!("cargo:rerun-if-env-changed=SOFUU_QTSQ_DIR");
    println!("cargo:rerun-if-env-changed=SOFUU_QTSQ_LIB");
    println!("cargo:rerun-if-env-changed=SOFUU_ZLIB_DIR");
    // ffi-4 (AUDIT-2026-09-07): the libuv/curl probes read these too — without
    // the declarations, flipping them (e.g. dist scripts switching uv/curl
    // source dirs) would NOT re-run this build script and the binary kept
    // linking the previous libraries.
    println!("cargo:rerun-if-env-changed=SOFUU_UV_DIR");
    println!("cargo:rerun-if-env-changed=SOFUU_CURL_STATIC_DIR");
    println!("cargo:rerun-if-env-changed=SOFUU_CURL_OPENSSL_LIB_DIR");
    println!("cargo:rerun-if-env-changed=VCPKG_INSTALLATION_ROOT");

    // ── libopus (opt-in, static only) ──────────────────────────────
    // The POSIX QTSQ archive's audio objects reference libopus. Release
    // links (LTO) prune those objects, but debug/test links pull them →
    // link fails without it. H-05 (AUDIT-2026-10-29): this probe used to run
    // unconditionally and emit whatever pkg-config found — on a Homebrew Mac
    // that is a DYNAMIC ``-lopus`` from /opt/homebrew/lib, which the shipped
    // v0.3.0-beta binary inherited (``otool -L`` showed libopus.0.dylib), so
    // the "standalone binary" claim failed on any Mac without opus installed.
    // It is now opt-in via SOFUU_LINK_OPUS=1 and asks pkg-config for the
    // STATIC archive only; the default release build links no opus at all.
    // P2-21 (AUDIT-2026-09-01) still applies: gate on HOST == TARGET so a
    // build-machine pkg-config result can never poison a cross link.
    let host = env::var("HOST").unwrap_or_default();
    let target = env::var("TARGET").unwrap_or_default();
    // H-05 follow-up: the QTSQ audio objects really are pulled in at this
    // (non-fat-LTO) release configuration, so "link no opus at all" is not a
    // workable default — it fails at link time on _opus_decoder_create. The
    // dependency is therefore always resolved STATICALLY: pkg-config is asked
    // for `--static` and every `-l` is emitted as `rustc-link-lib=static=`,
    // so `otool -L` shows no /opt/homebrew dylib and the binary stays
    // self-contained. Set SOFUU_NO_OPUS_AUDIO=1 to skip the probe entirely
    // (only correct for a libqtsq built without the opus audio objects).
    if has_qtsq
        && !is_windows
        && host == target
        && env::var("SOFUU_NO_OPUS_AUDIO").as_deref() != Ok("1")
    {
        if let Ok(out) = std::process::Command::new("pkg-config")
            .args(["--libs", "--static", "opus"])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                for tok in s.split_whitespace() {
                    if let Some(lib) = tok.strip_prefix("-l") {
                        println!("cargo:rustc-link-lib=static={}", lib);
                    } else if let Some(dir) = tok.strip_prefix("-L") {
                        println!("cargo:rustc-link-search=native={}", dir);
                    }
                }
            }
        }
    }

    // ── QTSQ layout guard (regression) ────────────────────────────
    // Compiles a C file of _Static_asserts against the checkout's
    // qtsq_format.h via the cc crate (finds cc/clang on POSIX, cl.exe on
    // Windows — a raw `cc` spawn has no MSVC equivalent). The object lands
    // in OUT_DIR and nothing is executed. A checkout that changes
    // sizeof/offsets fails the BUILD here instead of silently corrupting
    // brain files at runtime. Bump these expected values together with
    // the Rust mirrors in crates/sofuu-ffi/src/qtsq.rs.
    if has_qtsq {
        let qtsq_dir = qtsq_dir.as_deref().expect("has_qtsq implies SOFUU_QTSQ_DIR");
        let guard_src = out_dir.join("qtsq_layout_guard.c");
        std::fs::write(
            &guard_src,
            r#"#include <stddef.h>
#include <stdint.h>
#include "qtsq_format.h"
/* cc's default archive step warns about an empty TOC on macOS — a single
 * INITIALIZED symbol keeps the object in the .a as a defined global
 * (an uninitialized one becomes a common symbol, which ranlib ignores)
 * without affecting the asserts. */
int qtsq_layout_guard_present = 1;
_Static_assert(sizeof(qtsq_context_t) == 5032, "QTSQ_CONTEXT_SIZE drifted");
_Static_assert(offsetof(qtsq_context_t, header.data_type) == 10, "OFF_HEADER_DATA_TYPE drifted");
_Static_assert(offsetof(qtsq_context_t, header.strategy) == 5, "OFF_HEADER_STRATEGY drifted");
_Static_assert(offsetof(qtsq_context_t, schema) == 112, "OFF_SCHEMA drifted");
_Static_assert(offsetof(qtsq_schema_t, dimensions) == 68, "OFF_SCHEMA_DIMENSIONS drifted");
_Static_assert(offsetof(qtsq_schema_t, num_dims) == 100, "OFF_SCHEMA_NUM_DIMS drifted");
_Static_assert(offsetof(qtsq_context_t, security.security_version) == 400, "OFF_SECURITY_VERSION drifted");
_Static_assert(offsetof(qtsq_context_t, is_encrypted) == 4908, "OFF_IS_ENCRYPTED drifted");
_Static_assert(offsetof(qtsq_context_t, codec) == 5016, "OFF_CODEC drifted");
_Static_assert(offsetof(qtsq_context_t, quality) == 5020, "OFF_QUALITY drifted");
_Static_assert(offsetof(qtsq_context_t, stream_codec_id) == 5024, "OFF_STREAM_CODEC_ID drifted");

/* Explicit field accessors for the Rust side (M0.10): no Rust code reads a
 * byte offset into qtsq_context_t; the layout stays checked above by
 * offsetof/_Static_assert against the live checkout's header. */
unsigned char sofuu_qtsq_get_data_type(const qtsq_context_t *ctx) {
    return ctx ? ctx->header.data_type : 0;
}
unsigned char sofuu_qtsq_get_strategy(const qtsq_context_t *ctx) {
    return ctx ? ctx->header.strategy : 0;
}
int sofuu_qtsq_get_is_encrypted(const qtsq_context_t *ctx) {
    return ctx ? ctx->is_encrypted : 0;
}
unsigned char sofuu_qtsq_get_security_version(const qtsq_context_t *ctx) {
    return ctx ? ctx->security.security_version : 0;
}
unsigned char sofuu_qtsq_get_schema_num_dims(const qtsq_context_t *ctx) {
    return ctx ? ctx->schema.num_dims : 0;
}
uint32_t sofuu_qtsq_get_schema_dim(const qtsq_context_t *ctx, unsigned int i) {
    return (ctx && i < 8) ? ctx->schema.dimensions[i] : 0;
}
void sofuu_qtsq_set_codec(qtsq_context_t *ctx, unsigned char codec) {
    if (ctx) ctx->codec = codec;
}
"#,
        )
        .expect("write qtsq layout guard");
        let compiled = cc::Build::new()
            .file(&guard_src)
            .include(qtsq_dir.join("include"))
            .std("c11")
            .warnings(false)
            .try_compile("qtsq_layout_guard");
        if let Err(e) = compiled {
            panic!(
                "QTSQ layout guard failed: the checkout's qtsq_context_t no \
                 longer matches the Rust mirrors in qtsq.rs (sizeof=5032, \
                 offsets 10/112/68/100/4908). Update the mirrors and this \
                 guard together.\n{e}"
            );
        }
    }

    // ── System libsqlite3 (PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK Q1) ──────
    // Links the OS libsqlite3 (0 extra bytes in `./sofuu` on macOS/iOS;
    // dynamic link on Linux when present). SOFUU_NO_SQLITE=1 opts out;
    // SOFUU_SQLITE_LIB_DIR overrides the search path.
    let no_sqlite = env::var("SOFUU_NO_SQLITE").ok().as_deref() == Some("1");
    let sqlite_lib_dir = env::var("SOFUU_SQLITE_LIB_DIR").ok().filter(|s| !s.is_empty());
    let has_sqlite = if no_sqlite {
        false
    } else if let Some(dir) = &sqlite_lib_dir {
        println!("cargo:rustc-link-search=native={dir}");
        true
    } else if matches!(target_os.as_str(), "macos" | "ios") {
        true
    } else if matches!(target_os.as_str(), "linux" | "freebsd" | "android")
        && target_env != "musl"
    {
        Path::new("/usr/include/sqlite3.h").exists()
            || std::process::Command::new("pkg-config")
                .args(["--exists", "sqlite3"])
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
    } else {
        false
    };
    if has_sqlite {
        println!("cargo:rustc-link-lib=sqlite3");
        println!("cargo:rustc-cfg=has_sqlite");
    } else if !no_sqlite {
        println!("cargo:warning=sofuu-ffi: libsqlite3 not found — building without SQLite fallback");
    }

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", src.display());
    // The vendored C trees live outside src/ — without these a QuickJS or
    // libuv edit keeps the last build script output (and stale .a) silently.
    println!("cargo:rerun-if-changed={}", deps.join("quickjs").display());
    println!("cargo:rerun-if-changed={}", deps.join("libuv/include").display());
    println!("cargo:rerun-if-changed={}", deps.join("http-parser").display());
}
