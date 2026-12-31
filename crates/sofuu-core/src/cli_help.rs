// Pure CLI help/usage printers extracted from `main.rs` (H4).
use super::{print_runs_help, print_swarm_help, VERSION};

pub(crate) fn print_banner() {
    println!("\x1b[1;36m  ┌─────────────────────────────────┐");
    println!("  │   Sofuu (素風) Runtime          │");
    println!("  │   v{VERSION:<31}│");
    println!("  │   Simple/Pure Wind — AI-Native  │");
    println!("  └─────────────────────────────────┘\x1b[0m");
}

pub(crate) fn print_help() {
    print_banner();
    println!("\n\x1b[1mUsage:\x1b[0m");
    println!("  sofuu <command> [arguments] [flags]");
    println!("  sofuu                    Start interactive AI chat (alias of `sofuu chat`)");
    println!();
    println!("\x1b[1mAI Chat & Interactive Workspace:\x1b[0m");
    println!("  sofuu chat               Interactive AI chat with persistent session memory");
    println!("  sofuu chat -m <model>    Chat with a specific model alias or path");
    println!("  sofuu chat -p <provider> Chat with provider (openai, anthropic, llamacpp, ollama, vllm, lmstudio)");
    println!("  sofuu chat -k <key>      Set the API key for this session");
    println!("  sofuu chat --base-url <u> Override the provider endpoint URL");
    println!("  sofuu chat --ctx-window <n> Context window in tokens (0 = provider default, max 4M)");
    println!("  sofuu chat --max-output <n> Max output tokens per response (0 = provider default, max 384k)");
    println!("  sofuu chat --effort <lvl> Set reasoning/thinking effort (low, medium, high)");
    println!("  sofuu chat --sync <on|off> Session mesh cross-terminal synchronization (default on)");
    println!();
    println!("\x1b[1mScript Execution & Standalone Compiler:\x1b[0m");
    println!("  sofuu run <file.js|ts>   Run JavaScript or TypeScript with sub-20ms cold start");
    println!("  sofuu eval \"<code>\"      Evaluate JS inline (prints value; -q to silence)");
    println!("  sofuu repl               Interactive QuickJS evaluation REPL");
    println!("  sofuu bundle <entry.js>  Bundle nested ESM/TypeScript imports to a single file (-o <out.js>)");
    println!("  sofuu compile <entry>    Compile to standalone native binary (-o, --profile micro|lean|full, --target, --embed-brain, --policy|--dev)");
    println!("  sofuu inspect-binary <b> Inspect a compiled artifact offline: manifest, capabilities, hashes (--json)");
    println!("  sofuu sdk-verify         Third-party integration gate: header codes, ABI symbols, compile gate, refusal shapes (--json)");
    println!("  sofuu compile-bc <entry> Compile JavaScript/TypeScript directly to AOT QuickJS bytecode (-o <out.bc>)");
    println!("  sofuu install            Install dependencies from ./package.json");
    println!("  sofuu add <pkg>          Install an npm package directly");
    println!();
    println!("\x1b[1mGPU UI Emulator & AI Screenshot Verification:\x1b[0m");
    println!("  sofuu ui snapshot <app>  Headless clean/annotated/filmstrip PNG + audit JSON (--platform, --mode)");
    println!("  sofuu ui emu <app>       Interactive platform emulator shell (--platform, --watch)");
    println!("  sofuu ui profiles        List the five platform profiles and device presets");
    println!("  sofuu ui mcp             Serve persistent ui_emu_* tools over MCP stdio");
    println!();
    println!("\x1b[1mAutonomous Agents & Observability:\x1b[0m");
    println!("  sofuu agent list         List registered agent definitions (~/.sofuu/agents/*.js)");
    println!("  sofuu agent run <n> <t>  Run agent headless on task (--json for structured output, --model <m>)");
    println!("  sofuu logs               List recent agent execution runs: id, timestamp, steps, status");
    println!("  sofuu logs show <id>     Render one run's full event trace and tool calls");
    println!("  sofuu logs --follow      Stream active agent logs in real time (Ctrl-C exits)");
    println!("  sofuu logs --last-error  Post-mortem diagnostics box for the newest crash");
    println!("  sofuu runs               Trace-derived run index: list | show <id> | events <id> | gc");
    println!("  sofuu resume <id>        Resume an interrupted agent run from its last state checkpoint");
    println!("  sofuu runtime status     Show live on-demand workers, leases, idle time and TTLs");
    println!("  sofuu runtime drain      Stop every idle worker now instead of waiting for its TTL");
    println!();
    println!("\x1b[1mModel Context Protocol (MCP):\x1b[0m");
    println!("  sofuu mcp list           List configured MCP servers, active tools, and transports");
    println!("  sofuu mcp test <server>  Ping an MCP server and verify tools/resources connectivity");
    println!("  sofuu mcp inspect <cmd>  Inspect an MCP server, list schemas, or invoke a tool (--call <t> --args <j>)");
    println!("  sofuu mcp add <name> <cmd> Register a new MCP server in project/user configuration");
    println!("  sofuu mcp remove <name>  Unregister an MCP server");
    println!("  sofuu mcp init <name>    Scaffold a new TypeScript MCP server project");
    println!("  sofuu mcp link <target>  Configure MCP in Cursor IDE, Claude Desktop, or Windsurf");
    println!("  sofuu mcp build <srv.ts> Compile MCP server to ~2 MB standalone micro-binary (-o <path>)");
    println!();
    println!("\x1b[1mKaze Physical & Declarative Language:\x1b[0m");
    println!("  sofuu script run <f.kaze> Execute Kaze script on zero-GC arena VM (--fuel <n>, --cap k=v)");
    println!("  sofuu script check <f>   Validate Kaze syntax, physical units, and capability declarations");
    println!("  sofuu script compile <f> Compile Kaze to deterministic 4-byte .kazebc bytecode (-o <out>)");
    println!("  sofuu script repl        Interactive Kaze physical unit and expression REPL");
    println!("  sofuu script to-machine <f> Transpile Kaze to canonical machine S-expr");
    println!("  sofuu script to-human <f>   Transpile Kaze to canonical human syntax");
    println!("  sofuu script emit-c <f>     Emit portable ISO C99 source from a Kaze script");
    println!();
    println!("\x1b[1mAutonomous 24/7 Supervisor Daemon:\x1b[0m");
    println!("  sofuu daemon run <bin>   Run standalone agent under in-process supervisor (--every <duration>)");
    println!("  sofuu daemon install <b> Install agent as an OS service (Linux systemd / macOS launchd) (--every <d>, --name <n>)");
    println!("  sofuu daemon status [n]  Query status and health of managed agent services");
    println!("  sofuu daemon logs <name> Tail real-time service execution logs (-f)");
    println!("  sofuu daemon start <n>   Start a managed agent service");
    println!("  sofuu daemon stop <n>    Stop a running agent service");
    println!("  sofuu daemon restart <n> Restart a managed agent service");
    println!("  sofuu daemon uninstall <n> Unregister and remove an agent service unit");
    println!();
    println!("\x1b[1mOn-Device Vector Memory (QTSQ):\x1b[0m");
    println!("  sofuu brain stats <path> Records, dimensions, segments, generations, recovery counters");
    println!("  sofuu brain verify <path> Full cryptographic integrity scrub: manifest, segments, digests (--json)");
    println!("  sofuu brain repair <path> Quarantine torn segments and restore verified records");
    println!("  sofuu brain backup <s> <d> Atomic hardlink snapshot of sealed brain segments");
    println!("  sofuu brain restore <b> <d> Rebuild a healthy brain store from an archive backup");
    println!("  sofuu brain migrate <path> Convert legacy v1 flat .qtsq file to v2 segmented store");
    println!("  sofuu serve --brain <p>  Serve cognitive memory and agent APIs over HTTP/SSE (--port, --host, --token)");
    println!("  sofuu host               Chat host for the Android app: sessions, replay, approvals (--pair, --workspace)");
    println!("  sofuu gateway            Loopback webhook ingress for channels.json (--port, --host)");
    println!();
    println!("\x1b[1mRobotics, Drones & Physical Computing:\x1b[0m");
    println!("  sofuu drone observe      Receive MAVLink telemetry and emit the 1 Hz heartbeat");
    println!("  sofuu drone status       Query link, heartbeat, GPS fix, battery, and flight mode");
    println!("  sofuu drone send --command <MAV_CMD> Send one gated MAVLink command (e.g. NAV_RETURN_TO_LAUNCH)");
    println!("  sofuu drone mission <f>  Pre-flight and fly a waypoint mission file (--dry-run)");
    println!("  sofuu drone init <name>  Scaffold a drone mission policy template and example");
    println!("  sofuu drone why <m>      Explain what the hardware safety gate would decide");
    println!();
    println!("\x1b[1mDeveloper Workflow (Lint & Test):\x1b[0m");
    println!("  sofuu lint [paths]       Static reliability/safety/contract checks (JS/TS, Kaze, plugins, configs)");
    println!("  sofuu test [paths]       Isolated per-file test runner (*.test.* / *.spec.*) with native assertions");
    println!();
    println!("\x1b[1mPlugins & Extensibility (5-Shield Safety):\x1b[0m");
    println!("  sofuu plugin list        List installed plugins in ./plugins/ and ~/.sofuu/plugins/");
    println!("  sofuu plugin add <name>  Install plugin by name/package (--global, --force)");
    println!("  sofuu plugin validate <f> Validate plugin syntax, export interface, and microZod schema");
    println!("  sofuu plugin run <tool>  Execute a plugin tool under 5-shield safety boundaries");
    println!("  sofuu plugin test <tool> Alias of `plugin run`: execute the tool with the arguments you supply");
    println!("  sofuu plugin init <name> Scaffold a new plugin project (--category=tool|service|...)");
    println!("  sofuu plugin serve [n...] Serve installed plugins as an MCP server (--transport=stdio|http --port=8765)");
    println!();
    println!("\x1b[1mSecurity, Policies & Conformance:\x1b[0m");
    println!("  sofuu policy init        Scaffold a default R7 security policy file (sofuu.policy.json)");
    println!("  sofuu policy check <f>   Static audit: scan script/agent for required permissions");
    println!("  sofuu policy dry-run <f> Simulate execution against policy and report violations");
    println!("  sofuu policy why <rule>  Explain reasons for an R7 policy grant, jail, or denial");
    println!("  sofuu tools list         List tools permitted under current active security policy (--json)");
    println!("  sofuu capabilities       Print runtime capability manifest (SIMD, Metal, engine, sensors) as JSON");
    println!("  sofuu conformance        Run R7 security firewall and policy conformance verification suite");
    println!();
    println!("\x1b[1mSession Mesh & Output Archives:\x1b[0m");
    println!("  sofuu session list       List active multi-terminal sessions on this project");
    println!("  sofuu session show <id>  Show one session's full dialogue context and task state");
    println!("  sofuu session inspect <id> Inspect session storage manifest without payload text");
    println!("  sofuu session export <id> Export session state and memory to portable JSON file");
    println!("  sofuu session import <f> Import session state from JSON file");
    println!("  sofuu session repair <id> Rebuild a damaged session manifest");
    println!("  sofuu session migrate <id> Migrate a legacy flat session store to segmented format");
    println!("  sofuu session storage-stats <id> Show segment storage counters and dirty cache stats");
    println!("  sofuu session prune      Remove ended sessions older than 7 days");
    println!("  sofuu outputs list       List timestamped model reasoning and tool output archives");
    println!("  sofuu outputs show <id>  Decode and print one archived model/tool output");
    println!("  sofuu outputs search <q> Full-text search archived output summaries and content");
    println!("  sofuu outputs context <t> Build bounded historical context for prompt augmentation");
    println!("  sofuu outputs stats      Show output archive counters and storage footprint");
    println!("  sofuu outputs rebuild-index Rebuild output search index");
    println!("  sofuu outputs prune      Dry-run output retention candidates (use --apply to delete)");
    println!();
    println!("\x1b[1mLocal Inference, Edge Swarm & Diagnostics:\x1b[0m");
    println!("  sofuu infer <model.gguf> \"<prompt>\" Fast on-device CPU/Metal inference on GGUF models");
    println!("  sofuu swarm worker       Join distributed edge AI swarm cluster over LAN (layer pipelining)");
    println!("  sofuu swarm leader       Host edge AI swarm cluster and orchestrate distributed inference");
    println!("  sofuu dev [dir]          Start AI-native full-stack dev server with hot reload (experimental)");
    println!("  sofuu web [dir]          Alias of `sofuu dev`");
    println!("  sofuu build [dir]        Build the frontend to a production dist/ directory");
    println!("  sofuu preview [dir]      Serve a built dist/ directory without file watching");
    println!("  sofuu doctor             Run environment health check (QTSQ, Metal GPU, SIMD, policy)");
    println!("  sofuu version            Print version, commit hash, and target architecture");
    println!("  sofuu --js-gc-threshold <m> Set the QuickJS GC threshold in MiB (default 8-16 by host)");
    println!("  sofuu --js-mem-limit <m>    Set the QuickJS heap limit in MiB (default quarter of RAM)");
    println!("  sofuu licenses           Print open-source licenses and attribution");
    println!("  sofuu help               Print this help overview");
    println!("  sofuu <command> --help   Show detailed help and all flags for a subcommand");
    println!();
    println!("\x1b[1mInteractive Chat Shortcuts (inside chat TUI):\x1b[0m");
    println!("  /help                 Show chat commands and keybindings");
    println!("  /model <name>         Switch active model (or select from list)");
    println!("  /provider <name>      Switch active provider (openai, anthropic, llamacpp, ollama, etc.)");
    println!("  /providers            List configured providers and health status");
    println!("  /effort <low|med|high> Set reasoning / thinking effort level");
    println!("  /compact              Compact conversation context window");
    println!("  /clear                Clear dialogue history in current session");
    println!("  /brain                Inspect attached QTSQ vector memory statistics");
    println!("  /sessions             List active multi-terminal sessions");
    println!("  /work <task>          Broadcast active work item to session mesh");
    println!("  /done                 Mark active work item completed");
    println!("  /note <text>          Append shared note to project scratchpad");
    println!("  /notify <msg>         Broadcast high-priority notification to peers");
    println!("  /exit                 Exit interactive chat session");
    println!();
    println!("Session mesh: `sofuu chat` syncs with other sessions on the SAME project in real time.");
    println!("Disable with `--sync off`. Memory uses encrypted .qtsq segmented stores with cached KDF v2.");
    println!("\n\x1b[90mBuilt with Rust + QuickJS + C + QTSQ | MIT License · QTSQ engine: Apache-2.0\x1b[0m\n");
}

// ── R-29: per-subcommand help ─────────────────────────────────────
//
// `sofuu serve --help` used to START a real HTTP server on
// 127.0.0.1:7707 and create ~/.sofuu/serve_token, because no command
// parsed a help flag at all (only `swarm` did). A help request must be
// pure documentation: no runtime init, no listener, no token file, no state
// on disk. main() therefore checks wants_help() BEFORE any command arm
// runs — in particular before SofuuRuntime::init() and cmd_serve().
//
// Every flag below is one the parser actually accepts; the docs are derived
// from the parsers, not invented.

/// True when argv asks the SUBCOMMAND for help.
///
/// Only the first argument after the command (or a leading `-` flag token)
/// is considered, so `sofuu eval 'x --help'` still evaluates the string and
/// `sofuu run file.js --help` passes `--help` to the script — the code/args
/// of a command are never stolen as a help request.
pub(crate) fn wants_help(args: &[String]) -> bool {
    match args.get(2).map(String::as_str) {
        Some("-h") | Some("--help") | Some("help") => true,
        Some(first) if first.starts_with('-') => {
            args[2..].iter().any(|a| a == "-h" || a == "--help")
        }
        Some(_) => {
            /* CLI-007..009/CLI-075 (AUDIT-2026-11-08): 35 subcommands ignored
             * a trailing --help, and 'plugin init --help' scaffolded a plugin
             * literally named --help.ts. A management subcommand answers
             * --help from ANY position; the commands whose remaining words are
             * user code (a script path, source text, a prompt) keep passing it
             * through exactly as before. */
            const CODE_COMMANDS: &[&str] = &[
                "run", "eval", "script", "chat", "compile", "bundle", "serve", "infer", "dev",
                "web", "repl",
            ];
            /* The command name is args[1]; args[2] is its first argument. */
            let cmd_name = args.get(1).map(String::as_str).unwrap_or("");
            if CODE_COMMANDS.contains(&cmd_name) {
                return false;
            }
            args[3..].iter().any(|a| a == "-h" || a == "--help")
        }
        _ => false,
    }
}

/// Print help for `cmd`; returns false when the command has no help page
/// (the caller then falls through to the normal dispatch).
pub(crate) fn print_subcommand_help(cmd: &str) -> bool {
    match cmd {
        "serve" => print_serve_help(),
        "host" => print_host_help(),
        "gateway" => print_gateway_help(),
        "infer" => print_infer_help(),
        "dev" | "web" => print_dev_help(),
        "build" => {
            #[cfg(feature = "web-legacy")]
            sofuu_core::frontend::build::print_build_help();
            #[cfg(not(feature = "web-legacy"))]
            println!("Usage: sofuu build [dir]\n\nRequires the sofuu-web companion (`cargo build -p sofuu-web`) or --features web-legacy.");
        }
        "preview" => println!("Usage: sofuu preview [dir] [-p <port>] [--host <addr>] [--model <gguf>] [--mock]\n\nServe a `sofuu build` output without file-watch polling."),
        "chat" => print_chat_help(),
        "run" | "eval" => print_run_help(cmd),
        "repl" => println!(
            "Usage: sofuu repl\n\n\
             JavaScript REPL. Dot-commands: .help .clear .exit .version\n"
        ),
        "runtime" => println!(
            "Usage: sofuu runtime <drain|status> [--json]\n\n\
             Control the on-demand worker coordinator without starting a runtime.\n\
               status   Show live workers, leases and TTLs\n\
               drain    Ask every running coordinator to stop its idle workers now\n"
        ),
        "bundle" => println!(
            "Usage: sofuu bundle <entry.js> [-o <out.js>] [--transpiler=esbuild|swc|oxc|auto]\n\n\
             Bundle an ES module entry (npm resolution included) into one file.\n\
               -o, --out <out.js>   output path (default: printed to stdout)\n"
        ),
        "ui" => println!("{}", sofuu_core::emu_cli::USAGE),
        "install" => println!("Usage: sofuu install\n\nInstall the dependencies from ./package.json.\n"),
        "add" => println!(
            "Usage: sofuu add <package>[@version] [<package>…]\n\n\
             Install npm packages into ./node_modules (specs are validated before\n\
             any network or disk work).\n"
        ),
        "sdk-verify" => println!(
            "Usage: sofuu sdk-verify [--json] [--only <a,b>] [--binary <path>]\n\
             \x20                        [--capi] [--lifecycle] [--binary-client <cmd>]\n\n\
             The third-party integration gate. Every check starts a real process and\n\
             reads its real exit status: the header's error catalogue, the exported\n\
             symbol baseline, a strict-compile refusal that writes nothing, and the\n\
             refusal envelope a missing brain must produce. PASS/FAIL/SKIP are\n\
             reported per check and a SKIP is never counted as a pass.\n\
             Runs scripts/sdk_verify.sh from this checkout.\n"
        ),
        "inspect-binary" => println!(
            "Usage: sofuu inspect-binary <bin> [--json]\n\n\
             Read a compiled artifact's payload manifest, capability set, hashes and\n\
             budget OFFLINE. Nothing in the file is executed, so inspecting a binary\n\
             someone else built never runs their code.\n"
        ),
        "compile" => println!(
            "Usage: sofuu compile <entry.ts|js|kaze> [-o <out>] [--profile <lean|full|micro>] [--lean] [--full] [--with-inference] [--micro] [--base <path>] [--embed-brain <file.qtsq>] [--policy <file>] [--dev] [--no-verify] [--no-strip] [--transpiler=esbuild|swc|oxc|auto]\n\n\
             Compile an agent into a standalone executable: an ultra-lean runtime base\n\
             plus the entry's bundled bytecode and, optionally, a `.qtsq` brain appended\n\
             behind a 32-byte trailer. The result runs on any host with zero dependencies.\n\
               -o, --output <file>      output path (default: the entry's stem)\n\
               --profile <lean|full|micro>  compilation profile (default: lean)\n\
               --lean                   compile smallest possible binary (default, drops heavy GGUF/chat engines)\n\
               --micro, --mcp           minimal profile for MCP servers and single-purpose tools (~2 MB)\n\
               --full                   compile with all engines included (same as --with-inference)\n\
               --with-inference         bundle full local inference engine inside binary\n\
               --base <path>            use a custom base executable binary\n\
               --target <name>           pick a target base (darwin-arm64|darwin-x86_64|linux-x86_64|linux-arm64|windows-x86_64)\n\
               --embed-brain <file>     carry a brain; `sofuu.memory.embedded` opens it\n\
               --policy <file>          attach a policy document; strict builds require one\n\
                                        when the entry touches fs/net/exec/mcp/memory/ui/wasm\n\
               --no-policy              opt out of the closed-world policy requirement explicitly\n\
               --dev                    prototype build: findings are recorded, not enforced,\n\
                                        and the build manifest says `dev-unverified`\n\
               --strict                 force the strict gate (default; `--relaxed` turns it off)\n\
               --no-verify              skip the post-compile boot probe (recorded as unverified)\n\
               --no-strip               keep the base binary's symbols\n\n\
             Strict mode statically audits the bundle (`sofuu lint`'s rules, one scanner),\n\
             requires a closed-world policy for sensitive surfaces, verifies an embedded\n\
             brain to segment level, embeds a SHA-256 build manifest, and boots the emitted\n\
             artifact once (`SOFUU_AOT_VERIFY=1`) before publishing it. `sofuu inspect-binary\n\
             <bin>` reads that manifest back without executing anything.\n\n\
             The artifact is tied to the QuickJS build that produced it, so recompile\n\
             when upgrading `sofuu`. SOFUU_PLAIN=1 runs a compiled binary as a normal CLI.\n"
        ),
        "compile-bc" => println!(
            "Usage: sofuu compile-bc <input.js> <output.bc>\n\n\
             Compile a shipped JS driver to a QuickJS bytecode snapshot.\n"
        ),
        "agent" | "agents" => print_agent_help(),
        "logs" => print_logs_help(),
        "runs" => print_runs_help(),
        "resume" => print_resume_help(),
        "plugin" | "plugins" => print_plugin_help(),
        "session" | "sessions" => print_session_help(),
        "outputs" | "output" => print_outputs_help(),
        "doctor" => println!(
            "Usage: sofuu doctor [-m <model.gguf>] [--json] [--errors]\n\n\
             Health check: QTSQ codec, brain round-trip, context resolution.\n\
               -m, --model <path>   model to probe (default: configured)\n\
               --json               machine-readable report\n\
               --errors             print the runtime error catalogue as JSON\n"
        ),
        "script" => sofuu_core::script_cmd::print_help(),
        "lint" => sofuu_core::lint_cmd::print_help(),
        "test" => sofuu_core::test_cmd::print_help(),
        "daemon" => sofuu_core::daemon_cmd::print_help(),
        "capabilities" => println!(
            "Usage: sofuu capabilities\n\n\
             Print the runtime capability manifest as JSON (features, GPU\n\
             availability, inference backends, limits).\n"
        ),
        "tools" => println!(
            "Usage: sofuu tools list [--json]\n\n\
             List the tools the active policy allows, with schemas.\n"
        ),
        "policy" => println!(
            "Usage: sofuu policy init [--profile default|strict|offline] [--force] [--global] [--print]\n\
                    sofuu policy check <policy.json | script.ts> [--policy <file>] [--json] [--explain]\n\
                    sofuu policy dry-run <script.ts> [--policy <file>]\n\
                    sofuu policy why <op> [key=value …] [--policy <file>]\n\n\
             init    write .sofuu/policy.json (refuses to overwrite without --force)\n\
             check   validate a policy document, or statically audit a script's\n\
                     fetch/fs/shell/env/MCP requirements against the active policy\n\
             dry-run print each requirement the script implies and the would-be\n\
                     decision (static: the script is not executed)\n\
             why     explain one operation\n\n\
             Guard flags accepted by `sofuu run` and `sofuu chat`:\n\
               --read-only    fs.write off + shell disabled\n\
               --no-net       outbound network denied\n\
               --confirm-all  approval.mode always\n"
        ),
        "mcp" => println!(
            "Usage: sofuu mcp list\n\
                    sofuu mcp test <command line | http(s)://url>\n\
                    sofuu mcp inspect <name | command line | http(s)://url> [--call <tool> [--args <json>]]\n\
                    sofuu mcp add <name> <command> [args…]\n\
                    sofuu mcp remove <name>\n\
                    sofuu mcp init <name>\n\
                    sofuu mcp build <entry.ts|js> [-o <out>]\n\
                    sofuu mcp link <claude-desktop | cursor | windsurf>\n\n\
             Manage MCP servers, scaffold new servers, inspect tools, compile micro-binaries, and link to IDEs.\n"
        ),
        "conformance" => println!(
            "Usage: sofuu conformance [--suite <name>]\n\n\
             Run the built-in conformance checks against this binary.\n"
        ),
        "swarm" => print_swarm_help(),
        /* W7: `sofuu brain --help` — the module owns the page so the
         * subcommand list can never drift from the parser. */
        "brain" => sofuu_core::brain_cmd::print_help(),
        "drone" => {
            #[cfg(feature = "robotics")]
            sofuu_core::drone_cmd::print_help();
            #[cfg(not(feature = "robotics"))]
            println!("Usage: sofuu drone <subcommand>\n\nPreview robotics module is not compiled into this build; rebuild with --features robotics.");
        }
        "version" | "licenses" | "help" => print_help(),
        _ => return false,
    }
    true
}

pub(crate) fn print_serve_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu serve [options]\n\n\
         Serve the brain over HTTP (GET /health, POST /remember, GET /recall,\n\
         POST /share) with Bearer-token auth. The server runs as a shipped JS\n\
         driver on the normal runtime.\n\n\
         \x1b[1mOptions:\x1b[0m\n\
           -b, --brain <path>     brain store path (default: ~/.sofuu_brain.qtsq)\n\
           -m, --model <path>     local GGUF model to serve\n\
               --model-id <id>    model id advertised to clients\n\
               --infer            enable on-server inference for /share\n\
           -p, --port <n>         listen port 0-65535 (default: 7707)\n\
               --host <addr>      listen address (default: 127.0.0.1)\n\
           -t, --token <secret>   Bearer token; SOFUU_SERVE_TOKEN (env) wins and is\n\
                                  preferred, because --token is visible in `ps`\n\
               --policy <file>    policy file applied before the server starts\n\
               --channels-config <path>  channels.json for /webhooks/* routes\n\
               --channel <name>   select the active channel profile for this run\n\
               --public-health    answer GET /health without a token, for container\n\
                                  probes (tokenless /healthz and /livez always work)\n\n\
         \x1b[1mEnvironment:\x1b[0m\n\
           SOFUU_SERVE_TOKEN       auth token (takes precedence over --token)\n\
           SOFUU_HTTP_HEADERS_MS   pre-auth header deadline (default: 30000)\n\
           SOFUU_HTTP_IDLE_MS      post-request idle deadline (default: 600000)\n\n\
         Without a token, one is generated and written to ~/.sofuu/serve_token.\n\
         \x1b[90mThis page is documentation only: `sofuu serve --help` starts no\n\
         listener and creates no token.\x1b[0m\n"
    );
}

pub(crate) fn print_host_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu host [options]\n\n\
         Run this Mac as a chat host for the Android app. Host mode serves\n\
         chat-backed sessions (not the OpenAI-shaped H3 sessions): a client\n\
         submits a turn, streams /v1/sessions/:id/events, reconnects from its\n\
         cursor, and resolves approvals across disconnects.\n\n\
         \x1b[1mOptions:\x1b[0m\n\
           -p, --port <n>             listen port 0-65535 (default: 7707)\n\
               --host <addr>          listen address (default: 0.0.0.0)\n\
           -w, --workspace <path>     workspace the chat engine opens (default: cwd)\n\
               --name <name>          host name shown on the phone\n\
               --pair                 print a 6-digit pairing PIN (valid 10 min)\n\
               --approval-timeout <s> approval ceiling for tool calls (default: 900)\n\
           -t, --token <secret>       master bearer token; SOFUU_SERVE_TOKEN wins\n\
           -m, --model <path>         local GGUF model for the inference routes\n\
           -b, --brain <path>         brain store path\n\
               --model-id <id>        model id advertised to clients\n\
               --policy <file>        policy file applied before the host starts\n\
               --public-health        answer GET /health without a token\n\n\
         \x1b[1mPairing administration:\x1b[0m\n\
           sofuu host devices                 list paired phones and their ids\n\
           sofuu host revoke <device-id>      drop that token (next request 401; a live host uses SOFUU_SERVE_TOKEN or ~/.sofuu/serve_token)\n\n\
         \x1b[1mRoutes:\x1b[0m\n\
           GET  /v1/host                          identity + live posture\n\
           GET  /v1/sessions                      chat sessions\n\
           POST /v1/sessions                      create a session\n\
           GET  /v1/sessions/:id/snapshot         turns + cursor window + approvals\n\
           GET  /v1/sessions/:id/events?after_seq=N&follow=1\n\
           POST /v1/sessions/:id/runs             start a detached turn (202)\n\
           POST /v1/sessions/:id/runs/:run/cancel cancel the active turn\n\
           POST /v1/sessions/:id/approve          resolve a pending approval\n\
           POST /v1/pair                          exchange a PIN for a device token\n\n\
         \x1b[1mEnvironment:\x1b[0m\n\
           SOFUU_SERVE_TOKEN          master token (takes precedence over --token)\n\
           SOFUU_HTTP_HEADERS_MS      pre-auth header deadline (default: 30000)\n\
           SOFUU_HTTP_IDLE_MS         post-request idle deadline (default: 600000)\n\n\
         Without a token one is generated and written to ~/.sofuu/serve_token (0600).\n\
         \x1b[90mThis page is documentation only: `sofuu host --help` starts no\n\
         listener and creates no token.\x1b[0m\n"
    );
}

pub(crate) fn print_gateway_help() {    println!(
        "\x1b[1mUsage:\x1b[0m sofuu gateway [options]\n\n\
         Run the channel webhook ingress for channels.json. WhatsApp Cloud API\n\
         verification and signed event delivery arrive here; validated messages\n\
         are dispatched to `sofuu.channels.listen()` subscribers in-process.\n\n\
         \x1b[1mOptions:\x1b[0m\n\
           -p, --port <n>          listen port 0-65535 (default: 8788)\n\
               --host <addr>       listen address (default 127.0.0.1)\n\
               --channels-config <path>  channels.json file to use\n\
               --channel <name>    select the active channel profile\n\
               --policy <file>     policy applied before the gateway starts\n\n\
         \x1b[1mPublic ingress:\x1b[0m\n\
           A non-loopback --host is refused unless the policy opts in with\n\
           `channels.inbound.allow_public_bind: true`. Prefer a loopback bind\n\
           behind cloudflared / Tailscale Funnel / nginx TLS.\n\n\
         \x1b[1mEnvironment:\x1b[0m\n\
           SOFUU_CHANNELS_CONFIG   channels.json path (takes precedence)\n"
    );
}

pub(crate) fn print_dev_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu dev [dir] [options]\n\n\
         Start the AI-native frontend dev server (JSX/TSX bundling, live reload) (experimental).\n\n\
         \x1b[1mOptions:\x1b[0m\n\
           -p, --port <n>       listen port (default: 3000)\n\
           -h, --host <addr>    listen address (default: 127.0.0.1)\n\
           -m, --model <path>   local GGUF model for the dev assistant\n\
           --mock               opt in to a labelled mock AI stream (no model call)\n\
           --open               open the app in the default browser\n"
    );
}

pub(crate) fn print_chat_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu chat [options]      (bare `sofuu` does the same)\n\n\
         \x1b[1mOptions:\x1b[0m\n\
           -m, --model <name>        model to chat with\n\
           -p, --provider <name>     openai | anthropic | local | ollama | llamacpp |
                                     lmstudio | vllm\n\
           -k, --apikey <key>        API key for this session\n\
               --base-url <url>      override the provider endpoint\n\
                                     (llamacpp defaults to http://127.0.0.1:8080/v1)\n\
           -t, --threads <n>         inference threads (local provider)\n\
               --effort <level>      reasoning effort / thinking budget\n\
               --think <level>       alias of --effort\n\
               --brain               use the on-device brain\n\
               --sync on|off         session mesh sync (--no-sync is --sync off)\n\
               --ctx-window, --ctx <n>     context window in tokens (0 = provider default)\n\
               --max-output, --maxout, --max-tokens <n>   max output tokens per response\n\
               --on-error=<mode>     auto-retry | fail-stop | interactive;\n\
                                     sets SOFUU_ON_ERROR for this session\n\n\
         \x1b[1mEnvironment:\x1b[0m\n\
           SOFUU_ON_ERROR         terminal-failure policy, same three values;\n\
                                  --on-error exports it for the session it starts\n\n\
         Chat commands are listed in `sofuu help`.\n"
    );
}

pub(crate) fn print_run_help(cmd: &str) {
    if cmd == "run" {
        println!(
            "\x1b[1mUsage:\x1b[0m sofuu run <file.js|file.ts> [options]\n\n\
             Evaluate a file as an ES module on a fresh runtime, then drain the\n\
             event loop (timers, I/O, promise chains).\n\n\
             \x1b[1mUI & runtime options:\x1b[0m\n\
               --ui               open the native 2D GPU UI window (`sofuu.ui`)\n\
               --policy <file>    enforce a capability policy file\n\
               --read-only, --no-net, --confirm-all\n\n\
             \x1b[1mExit status:\x1b[0m\n\
               0    the script completed\n\
               1    an uncaught exception, an unhandled promise rejection, or a\n\
                    microtask-queue overflow\n\
               N    whatever the script passed to process.exit(N), or set via\n\
                    process.exitCode = N\n\n\
             \x1b[1mPer-agent configuration:\x1b[0m\n\
               --setup-model, --edit-model, --list-models, --models-config\n\
               --setup-channel, --edit-channel, --list-channels, --channels-config\n\
               --channel <name>   select a channels.json profile for this run\n"
        );
    } else {
        println!(
            "\x1b[1mUsage:\x1b[0m sofuu eval \"<code>\" [options]\n\n\
             Evaluate a JavaScript string on a fresh runtime, then print the value the\n\
             string completed with — formatted the way `sofuu repl` formats its results.\n\
             Nothing is printed when that value is `undefined` (a program of statements,\n\
             or `console.log(...)`, which returns undefined), when it is a Promise (log\n\
             from its `.then` instead), or when the code throws: a failed eval reports on\n\
             stderr and exits 1, exactly like `sofuu run`.\n\n\
             \x1b[1mOptions:\x1b[0m\n\
               -q, --no-print    print no completion value — the old silent form, for\n\
                                 scripts that only want the code's side effects\n\n\
             Same exit-status rules as `sofuu run`.\n"
        );
    }
}

pub(crate) fn print_agent_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu agent <subcommand>\n\n\
           list                       list agent definitions (~/.sofuu/agents/*.js)\n\
           run <name> <task…> [--json] run one agent headless\n\
           init <name>                scaffold ~/.sofuu/agents/<name>.js\n\
           validate <file.js>         dry-run a definition with precise errors\n\
           show <name>                print the resolved definition as JSON\n\
           update <name> --source <f> validate a new source, then replace the file\n\
           remove <name>              delete the definition (source moves to .trash/)\n\
           eval <suite.jsonl>         score real runs against declared expectations\n\n\
         \x1b[1mOptions:\x1b[0m\n\
               --json             emit the result as JSON (run)\n\
               --on-error=<mode>  auto-retry | fail-stop | interactive (run)\n\
               --policy <file>    policy file applied before the agent starts\n"
    );
}

/// OBSERVABILITY-SPEC §4. Every flag below is one cmd_logs accepts; a bare
/// run id is shorthand for show.
pub(crate) fn print_logs_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu logs [subcommand]\n\n\
           list | ls                 recent runs (default): id, start, steps, status\n\
           show <run_id>             rendered event trace for one run\n\
           follow [run_id]           stream a run's log (Ctrl-C exits)\n\
           last-error [run_id]       post-mortem box for the newest crash\n\n\
         \x1b[1mOptions:\x1b[0m\n\
           -f, --follow              same as follow\n\
               --last-error          same as last-error\n\n\
         Agent runs log to .sofuu/logs/agent-<run_id>.jsonl, chat sessions to\n\
         .sofuu/sessions/<sid>/events.ndjson, crash cards to .sofuu/crashes/.\n\
         Rendering lives in the shipped driver src/js/observability.js.\n"
    );
}

/// OBSERVABILITY-SPEC §4. --force and --step=N are the two knobs a resume
/// needs; --agent exists because a log that lost its run_start event cannot
/// name the definition to re-enter.
pub(crate) fn print_resume_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu resume <run_id> [options]\n\n\
         Continue an interrupted agent run from its last checkpoint: the loop\n\
         re-enters at the checkpoint's step with the same messages, task, model\n\
         and provider, so a crash costs one turn instead of the whole run.\n\n\
         \x1b[1mOptions:\x1b[0m\n\
               --step=<n>         resume from the checkpoint recorded at step n\n\
                                  (default: the newest checkpoint)\n\
               --force            resume a run whose log already ended in\n\
                                  run_complete; without it a finished run is\n\
                                  refused, because replaying it may spend tokens\n\
                                  on an answer that already exists\n\
               --agent=<name>     which definition to re-enter (default: the\n\
                                  run_start event's name)\n\
               --on-error=<mode>  auto-retry | fail-stop | interactive\n\
               --allow            approve a run parked with approvalMode 'async'\n\
                                  and continue it (token read from .sofuu/state)\n\
               --deny             deny the parked tool call and let the run\n\
                                  continue in-band with the refusal\n\
               --approval-token=<t>  token from the approval request, when the\n\
                                  state store is not reachable from here\n\
               --approval-id=<id> approval id echoed in the request\n\
               --json             emit the result as JSON\n\
               --policy <file>    policy file applied before the run resumes\n"
    );
}

pub(crate) fn print_plugin_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu plugin <subcommand>\n\n\
           list [--json]                        list installed plugins\n\
           validate <file.js|file.ts>           validate syntax, exports, schema\n\
           run <tool_name> [args_json]          execute one plugin tool\n\
           test <tool_name> [args_json]         alias of run, isolated execution\n\
           init <name> [--category=<kind>]      scaffold a plugin\n\
           serve [names...] [--transport=stdio|http]  expose plugins over MCP\n\
           add <name> [--global] [--force]      install an official plugin (llamacpp, ollama)\n\n\
         \x1b[1mOptions:\x1b[0m\n\
               --policy <file>    policy file applied before the plugin runs\n"
    );
}

pub(crate) fn print_session_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu session <subcommand>\n\n\
           list | ls                 list sessions on this project (default)\n\
           show | info <id>          full session context\n\
           inspect <id>              storage view without payload text\n\
           repair <id>               rebuild a damaged segmented manifest\n\
           migrate <id>              migrate one legacy flat session\n\
           storage-stats | stats <id>  segment/storage counters\n\
           prune | clean             remove ended sessions older than 7 days\n\
           export <id> [--out <f>]   portable session document (secrets stripped)\n\
           import <file|->           validate + persist a session document\n"
    );
}

pub(crate) fn print_outputs_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu outputs <subcommand>\n\n\
           list | ls [--session <id>] [--kind <k>] [--status <s>] [--limit <n>]\n\
           show | get <output-id>\n\
           search <text>\n\
           context <task>\n\
           stats | info\n\
           rebuild-index | repair\n\
           prune [--dry-run|--apply] [--older-than <s>] [--max-bytes <n>] [--max-count <n>]\n\n\
         `prune` is a dry run unless --apply is given.\n"
    );
}

pub(crate) fn print_infer_help() {
    println!(
        "\x1b[1mUsage:\x1b[0m sofuu infer <model.gguf> \"<prompt>\" [options]\n\
                 sofuu infer <model.gguf> --score <file> [options]\n\n\
         On-device inference over a local GGUF file. The prompt is the positional\n\
         argument; -p/--prompt is an alias. Unknown flags are reported, not dropped.\n\n\
         \x1b[1mGeneration:\x1b[0m\n\
               -p, --prompt <text>         prompt (same as the positional argument)\n\
           -n, --max-tokens <n>        tokens to generate (default: 256)\n\
               --temp, --temperature <f>  sampling temperature (default: 0.7)\n\
           -t, --threads <n>           worker threads (0 = auto)\n\
               --chat                  wrap the prompt in the model's own chat template\n\
               --trace <file>          write a per-token JSON trace\n\n\
         \x1b[1mContext / attention:\x1b[0m\n\
           -c, --ctx <n>               custom context length (0 = model default)\n\
               --swa, --sliding-window <n>  sliding-window attention size (0 = model default)\n\
               --snapkv                SnapKV attention eviction\n\
               --dynamic-ffn           dynamic FFN width\n\
               --lookahead             speculative lookahead decoding (default on)\n\
               --no-lookahead          serial decoding (same as SOFUU_LOOKAHEAD=0)\n\n\
         \x1b[1mKV cache / memory:\x1b[0m\n\
               --kv-dtype <d>          KV cache dtype: f32 | 4 | 2 | 8 | f16k (aliases:\n\
                                       q4/4bit, q2/2bit, q8/8bit, k16)\n\
               --kivi                  quantized KIVI KV stream on the CPU layer loop\n\
               --kivi-bits <n>         KIVI bit width (default: 4)\n\
               --streaming-weights, --cache-bypass  stream weights instead of caching them\n\n\
         \x1b[1mPlacement:\x1b[0m\n\
               --ngl, --gpu-layers <n>  layers to place on the GPU (default: 999 = all)\n\
               --gpu                   prefer the GPU (same as --gpu-layers 999)\n\
               --cpu                   CPU only (same as --gpu-layers 0)\n\n\
         \x1b[1mScoring:\x1b[0m\n\
               --score <file>          score a file instead of generating (prompt unused;\n\
                                       may directly follow the model path)\n\
               --score-window <n>      scoring window size (0 = whole file)\n\n\
         \x1b[1mEnvironment:\x1b[0m\n\
           SOFUU_LOOKAHEAD=0           same as --no-lookahead\n\
           SOFUU_KV_RING=<n>           KIVI ring-KV size (default: 4096, min 256)\n\n\
         \x1b[1mAcceleration Plugins:\x1b[0m\n\
           sofuu plugin add llamacpp   install production llama.cpp bridge (Metal/CUDA)\n"
    );
}
