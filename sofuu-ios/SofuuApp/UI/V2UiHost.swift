// V2UiHost.swift — the shared v2 `sofuu.ui` tree on the embedded Metal canvas.
//
// PLAN-GPU-UI-AND-EMULATOR-UPGRADES U7 convergence: iOS and macOS render the
// exact same `sofuu-android-v-2/app/src/main/assets/v2_ui` app that Android and
// the native `sofuu-desktop` shell render. The bundle is generated from the
// tracked sources by `scripts/v2_ui_bundle.js` in a post-build phase, then
// evaluated on the engine thread after `sofuu_ui_attach_runtime` installs the
// `__sofuu_ui_*` globals. There is no SwiftUI chat fallback behind this view;
// `Shell` stays in the tree only as the source for host overlays/settings.
//
// Keep this file in sync with the macOS copy (the two apps share the engine and
// the `GpuUiMetalView` contract verbatim).

import SwiftUI

@MainActor
final class SofuuV2Host: ObservableObject {
    enum Status: Equatable {
        case waiting(String)
        case mounted
        case failed(String)
    }

    @Published private(set) var status: Status = .waiting("engine")
    @Published private(set) var dark = false

    private weak var canvas: GpuUiMetalView?
    private weak var engine: SofuuEngine?
    private var bundle: String?
    private var bundleError: String?
    private var workspace = ""
    private var viewport: CGSize = .zero
    private var topInset: CGFloat = 0
    private var bottomInset: CGFloat = 0
    private var engineReady = false
    private var mountedSession: OpaquePointer?
    private var mountedCanvas: ObjectIdentifier?
    private var hostBridge: V2HostBridge?
    private var bridgeTimer: Timer?
    private var pumpInFlight = false

    /// Bind a freshly-created canvas. Safe to call again after SwiftUI
    /// recreates the representable: the session pointer decides whether this
    /// is the first mount or an in-place remount.
    func attach(
        canvas: GpuUiMetalView,
        engine: SofuuEngine,
        dark: Bool,
        workspace: String,
        topInset: CGFloat,
        bottomInset: CGFloat
    ) {
        self.canvas = canvas
        self.engine = engine
        self.dark = dark
        self.workspace = workspace
        self.topInset = topInset
        self.bottomInset = bottomInset
        if let hostBridge {
            hostBridge.update(engine: engine, workspace: workspace)
        } else {
            hostBridge = V2HostBridge(engine: engine, workspace: workspace)
        }
        if bundle == nil, bundleError == nil { loadBundle() }

        canvas.onViewport = { [weak self] size, top, bottom in
            guard let self else { return }
            self.viewport = size
            self.topInset = top
            self.bottomInset = bottom
            self.remountIfReady()
        }
        if canvas.bounds.width > 1, canvas.bounds.height > 1 {
            viewport = canvas.bounds.size
        }
        startHostPump()
        remountIfReady()
    }

    func setEngineReady(_ ready: Bool) {
        engineReady = ready
        if ready {
            remountIfReady()
        } else {
            mountedSession = nil
            mountedCanvas = nil
            pumpInFlight = false
            status = .waiting("engine")
        }
    }

    func setDark(_ value: Bool) {
        guard dark != value else { return }
        dark = value
        remountIfReady()
    }

    func updateWorkspace(_ value: String) {
        hostBridge?.updateWorkspace(value)
        guard workspace != value else { return }
        workspace = value
        remountIfReady()
    }

    // ── Host-action pump ────────────────────────────────────────────
    //
    // bridge.js queues `{id, action, args}` on the runtime thread; drain it
    // at 10 Hz, service each entry natively, and resolve it through
    // `__sofuu_host_resolve`. The queue is only non-empty after a tap, so
    // the idle cost is one tiny eval per tick while the canvas is mounted.

    private func startHostPump() {
        guard bridgeTimer == nil else { return }
        let timer = Timer(timeInterval: 0.1, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.pumpHostBridge() }
        }
        RunLoop.main.add(timer, forMode: .common)
        bridgeTimer = timer
    }

    private func pumpHostBridge() {
        guard engineReady, !pumpInFlight, let engine else { return }
        pumpInFlight = true
        engine.takeV2HostRequests { [weak self] raw in
            guard let self else { return }
            self.pumpInFlight = false
            guard let raw, !raw.isEmpty, raw != "[]" else { return }
            self.dispatchHostRequests(raw)
        }
    }

    private func dispatchHostRequests(_ raw: String) {
        guard let data = raw.data(using: .utf8),
              let list = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]]
        else { return }
        for entry in list {
            guard let id = entry["id"] as? String,
                  let action = entry["action"] as? String else { continue }
            let args = parseJSONObject(entry["args"] as? String ?? "{}") ?? [:]
            hostBridge?.handle(V2HostRequest(id: id, action: action, args: args))
        }
    }

    deinit {
        bridgeTimer?.invalidate()
    }

    private func loadBundle() {
        guard let url = Bundle.main.url(forResource: "v2_ui.bundle", withExtension: "js") else {
            bundleError = "v2_ui.bundle.js is missing from the app bundle"
            status = .failed(bundleError!)
            return
        }
        do {
            bundle = try String(contentsOf: url, encoding: .utf8)
        } catch {
            bundleError = "cannot read v2_ui.bundle.js: \(error)"
            status = .failed(bundleError!)
        }
    }

    private func remountIfReady() {
        guard engineReady,
              let engine,
              let canvas,
              let session = canvas.uiSession,
              let bundle,
              viewport.width > 1,
              viewport.height > 1 else { return }

        // A recreated SwiftUI representable gets a fresh GpuUiMetalView; the
        // allocator can hand the new session the old pointer, so compare the
        // canvas identity too and re-attach instead of remounting blind.
        let canvasID = ObjectIdentifier(canvas)
        if mountedSession == session, mountedCanvas == canvasID {
            engine.updateV2Host(
                width: viewport.width,
                height: viewport.height,
                top: topInset,
                bottom: bottomInset,
                dark: dark,
                workspace: workspace)
            return
        }

        mountedSession = session
        mountedCanvas = canvasID
        status = .waiting("mounting")
        engine.mountV2Host(
            session: session,
            bundle: bundle,
            width: viewport.width,
            height: viewport.height,
            top: topInset,
            bottom: bottomInset,
            dark: dark,
            workspace: workspace
        ) { [weak self] ok, error in
            guard let self else { return }
            if ok {
                self.status = .mounted
            } else {
                self.mountedSession = nil
                self.mountedCanvas = nil
                self.status = .failed(error ?? "v2 bundle eval failed")
            }
        }
    }
}

/// The primary screen for both Apple apps: the embedded Metal canvas running
/// the shared v2 tree. Engine/menu overlays still ride above it in the app
/// roots; this view owns only the app content.
struct SofuuV2Root: View {
    @ObservedObject var store: AppStore
    var dark: Bool
    var topInset: CGFloat = 0

    @StateObject private var host = SofuuV2Host()

    var body: some View {
        ZStack {
            GpuUiCanvas(
                title: "Sofuu",
                theme: dark ? "dark" : "light",
                topInset: topInset
            ) { view in
                host.attach(
                    canvas: view,
                    engine: store.engine,
                    dark: dark,
                    workspace: store.state.projectDir ?? "",
                    topInset: topInset,
                    bottomInset: 0)
            }
            .ignoresSafeArea()

            if case .failed(let message) = host.status {
                VStack(spacing: 8) {
                    Text("Sofuu UI could not start")
                        .font(.headline)
                    Text(message)
                        .font(.system(size: 12, design: .monospaced))
                        .multilineTextAlignment(.center)
                }
                .padding(20)
                .foregroundColor(.white)
                .background(Color.black.opacity(0.78))
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .padding(24)
            }
        }
        .onAppear {
            host.setEngineReady(store.state.engineReady)
            host.updateWorkspace(store.state.projectDir ?? "")
        }
        .onChange(of: store.state.engineReady) { ready in
            host.setEngineReady(ready)
        }
        .onChange(of: store.state.projectDir) { path in
            host.updateWorkspace(path ?? "")
        }
        .onChange(of: dark) { value in
            host.setDark(value)
        }
    }
}
