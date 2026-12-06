// V2HostBridge.swift — Apple side of the shared v2 host-action ABI.
//
// `v2_ui/bridge.js` installs a polled queue when the host seeds
// `__v2.hostBridge = "queue"`; `SofuuV2Host` drains it every 100 ms and hands
// each `{id, action, args}` entry here. Every handler answers with the same
// typed envelope Android's `AndroidBridge.kt` returns, and async OS work
// resolves later through `__sofuu_host_resolve`. Nothing fabricates success:
// a denied permission, cancelled panel or unknown action is an error code the
// shared screens render.
//
// Ported actions: file.pick, mic.start/mic.stop (+ voice_amplitude events),
// notify, models.listLocal and memory.status. `file.save`, clipboard and the
// LAN/HTTP actions still belong to the Android host and answer
// `E_HOST_UNKNOWN` here until they are ported.
//
// Keep this file in sync with the macOS copy (the two apps share the engine
// and the `GpuUiMetalView` contract verbatim).

import AVFoundation
import Darwin
import Foundation
@preconcurrency import UserNotifications

#if os(macOS)
import AppKit
import UniformTypeIdentifiers
#else
import UIKit
import UniformTypeIdentifiers
#endif

struct V2HostRequest {
    let id: String
    let action: String
    let args: JSONObject
}

@MainActor
final class V2HostBridge: NSObject {
    private weak var engine: SofuuEngine?
    private var workspace: String
    private var mic: V2MicCapture?
    private var pendingPickID: String?

    init(engine: SofuuEngine, workspace: String) {
        self.engine = engine
        self.workspace = workspace
        super.init()
    }

    func update(engine: SofuuEngine, workspace: String) {
        self.engine = engine
        self.workspace = workspace
    }

    func updateWorkspace(_ value: String) {
        workspace = value
    }

    // ── Dispatch ────────────────────────────────────────────────────

    func handle(_ request: V2HostRequest) {
        switch request.action.lowercased() {
        case "file.pick", "device.pickfile":
            pickFile(request)
        case "mic.start", "device.startvoice":
            startMic(request)
        case "mic.stop", "device.stopvoice":
            stopMic(request)
        case "notify":
            postNotification(request)
        case "models.listlocal":
            listModels(request)
        case "memory.status":
            memoryStatus(request)
        default:
            resolve(request.id, [
                "ok": false,
                "code": "E_HOST_UNKNOWN",
                "message": "unknown host action: \(request.action)",
            ])
        }
    }

    private func resolve(_ id: String, _ envelope: JSONObject) {
        engine?.resolveV2HostRequest(id: id, envelopeJson: jsonEncode(envelope))
    }

    // ── file.pick ───────────────────────────────────────────────────

    private func pickFile(_ request: V2HostRequest) {
        #if os(macOS)
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if let types = request.args["types"] as? [String] {
            let contentTypes = types
                .filter { $0 != "*/*" && $0 != "*" }
                .compactMap { UTType(filenameExtension: $0.replacingOccurrences(of: ".", with: "")) }
            if !contentTypes.isEmpty { panel.allowedContentTypes = contentTypes }
        }
        panel.begin { [weak self] response in
            guard let self else { return }
            guard response == .OK, let url = panel.url else {
                self.resolve(request.id, [
                    "ok": false,
                    "code": "E_FILE_PICK_CANCELLED",
                    "message": "file picker cancelled",
                ])
                return
            }
            self.resolve(request.id, [
                "ok": true,
                "path": url.path,
                "name": url.lastPathComponent,
            ])
        }
        #else
        if pendingPickID != nil {
            resolve(request.id, [
                "ok": false,
                "code": "E_FILE_PICK_BUSY",
                "message": "a document picker is already open",
            ])
            return
        }
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: [.item], asCopy: true)
        picker.delegate = self
        picker.allowsMultipleSelection = false
        pendingPickID = request.id
        present(picker, requestID: request.id)
        #endif
    }

    #if os(iOS)
    private func present(_ controller: UIViewController, requestID: String) {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        let scene = scenes.first { $0.activationState == .foregroundActive } ?? scenes.first
        var top = scene?.windows.first { $0.isKeyWindow }?.rootViewController
        while let next = top?.presentedViewController { top = next }
        guard let top else {
            pendingPickID = nil
            resolve(requestID, [
                "ok": false,
                "code": "E_HOST_NO_WINDOW",
                "message": "no view controller to present the picker",
            ])
            return
        }
        top.present(controller, animated: true)
    }
    #endif

    // ── mic.start / mic.stop ────────────────────────────────────────

    private func startMic(_ request: V2HostRequest) {
        if let mic, mic.isRunning {
            resolve(request.id, [
                "ok": true,
                "format": "s16le",
                "sampleRate": Int(mic.sampleRate),
                "channels": 1,
                "streaming": true,
            ])
            return
        }
        V2MicCapture.requestAccess { [weak self] granted in
            guard let self else { return }
            guard granted else {
                self.resolve(request.id, [
                    "ok": false,
                    "code": "E_MIC_DENIED",
                    "message": "microphone permission denied",
                ])
                return
            }
            let capture = V2MicCapture()
            self.mic = capture
            capture.onLevel = { [weak self] level in
                self?.engine?.emitV2HostEvent(
                    "voice_amplitude",
                    payloadJson: jsonEncode(["amplitude": level]))
            }
            do {
                try capture.start()
                self.resolve(request.id, [
                    "ok": true,
                    "format": "s16le",
                    "sampleRate": Int(capture.sampleRate),
                    "channels": 1,
                    "streaming": true,
                ])
            } catch {
                self.mic = nil
                self.resolve(request.id, [
                    "ok": false,
                    "code": "E_MIC_UNAVAILABLE",
                    "message": String(describing: error),
                ])
            }
        }
    }

    private func stopMic(_ request: V2HostRequest) {
        mic?.stop()
        mic = nil
        engine?.emitV2HostEvent("voice_amplitude", payloadJson: jsonEncode(["amplitude": 0.0]))
        resolve(request.id, ["ok": true, "stopped": true])
    }

    // ── notify ──────────────────────────────────────────────────────

    private func postNotification(_ request: V2HostRequest) {
        let title = request.args.optString("title", "Sofuu")
        let body = request.args.optString("body", "")
        let center = UNUserNotificationCenter.current()

        func deliver() {
            let content = UNMutableNotificationContent()
            content.title = title
            content.body = body
            content.sound = .default
            let item = UNNotificationRequest(
                identifier: UUID().uuidString, content: content, trigger: nil)
            center.add(item) { [weak self] error in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if let error {
                        self.resolve(request.id, [
                            "ok": false,
                            "code": "E_NOTIFY",
                            "message": String(describing: error),
                        ])
                    } else {
                        self.resolve(request.id, ["ok": true, "delivered": true])
                    }
                }
            }
        }

        center.getNotificationSettings { settings in
            DispatchQueue.main.async {
                switch settings.authorizationStatus {
                case .authorized, .provisional, .ephemeral:
                    deliver()
                case .notDetermined:
                    center.requestAuthorization(options: [.alert, .sound]) { granted, _ in
                        DispatchQueue.main.async {
                            if granted {
                                deliver()
                            } else {
                                self.resolve(request.id, [
                                    "ok": false,
                                    "code": "E_NOTIFY_DENIED",
                                    "message": "notification permission denied",
                                ])
                            }
                        }
                    }
                default:
                    self.resolve(request.id, [
                        "ok": false,
                        "code": "E_NOTIFY_DENIED",
                        "message": "notification permission denied",
                    ])
                }
            }
        }
    }

    // ── models.listLocal ────────────────────────────────────────────

    private func listModels(_ request: V2HostRequest) {
        let fm = FileManager.default
        var directories: [URL] = []
        if !workspace.isEmpty {
            let root = URL(fileURLWithPath: workspace, isDirectory: true)
            directories.append(root.appendingPathComponent("models", isDirectory: true))
            directories.append(root)
        }
        if let support = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            directories.append(support.appendingPathComponent("Sofuu/models", isDirectory: true))
        }
        #if os(macOS)
        directories.append(fm.homeDirectoryForCurrentUser.appendingPathComponent("Downloads"))
        #else
        if let documents = fm.urls(for: .documentDirectory, in: .userDomainMask).first {
            directories.append(documents)
        }
        #endif

        var seen = Set<String>()
        var items: [JSONObject] = []
        for directory in directories where items.count < 40 {
            guard let entries = try? fm.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.fileSizeKey],
                options: [.skipsHiddenFiles, .skipsSubdirectoryDescendants]) else { continue }
            for url in entries where url.pathExtension.lowercased() == "gguf" {
                let key = url.standardizedFileURL.path
                guard seen.insert(key).inserted else { continue }
                let bytes = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                items.append([
                    "name": url.lastPathComponent,
                    "size": Self.formatBytes(bytes),
                    "ctx": "—",
                    "path": url.path,
                ])
                if items.count >= 40 { break }
            }
        }
        items.sort { ($0["name"] as? String ?? "") < ($1["name"] as? String ?? "") }
        resolve(request.id, ["ok": true, "items": items])
    }

    private static func formatBytes(_ bytes: Int) -> String {
        guard bytes > 0 else { return "—" }
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowedUnits = [.useMB, .useGB]
        return formatter.string(fromByteCount: Int64(bytes))
    }

    // ── memory.status ───────────────────────────────────────────────

    private func memoryStatus(_ request: V2HostRequest) {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(
            MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rebound in
                task_info(
                    mach_task_self_,
                    task_flavor_t(MACH_TASK_BASIC_INFO),
                    rebound,
                    &count)
            }
        }
        guard result == KERN_SUCCESS else {
            resolve(request.id, [
                "ok": false,
                "code": "E_MEMORY",
                "message": "task_info failed: \(result)",
            ])
            return
        }
        resolve(request.id, [
            "ok": true,
            "lowMemory": false,
            "residentKiB": Int(info.resident_size / 1024),
        ])
    }
}

#if os(iOS)
extension V2HostBridge: UIDocumentPickerDelegate {
    func documentPicker(
        _ controller: UIDocumentPickerViewController,
        didPickDocumentsAt urls: [URL]
    ) {
        guard let id = pendingPickID else { return }
        pendingPickID = nil
        guard let url = urls.first else {
            resolve(id, [
                "ok": false,
                "code": "E_FILE_PICK",
                "message": "the picker returned no document",
            ])
            return
        }
        resolve(id, ["ok": true, "path": url.path, "name": url.lastPathComponent])
    }

    func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
        guard let id = pendingPickID else { return }
        pendingPickID = nil
        resolve(id, [
            "ok": false,
            "code": "E_FILE_PICK_CANCELLED",
            "message": "file picker cancelled",
        ])
    }
}
#endif

// ── Microphone capture ──────────────────────────────────────────────
//
// One AVAudioEngine tap feeds the orb. It does not record a file: the shared
// composer only needs a live 0…1 level until `mic.stop`, and writing a WAV
// would be a side effect the v2 screens never asked for.

final class V2MicCapture {
    private let engine = AVAudioEngine()
    private(set) var isRunning = false
    private(set) var sampleRate: Double = 0
    var onLevel: ((Float) -> Void)?

    static func requestAccess(_ done: @escaping (Bool) -> Void) {
        #if os(macOS)
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async { done(granted) }
        }
        #else
        let session = AVAudioSession.sharedInstance()
        switch session.recordPermission {
        case .granted:
            done(true)
        case .denied:
            done(false)
        default:
            session.requestRecordPermission { granted in
                DispatchQueue.main.async { done(granted) }
            }
        }
        #endif
    }

    func start() throws {
        if isRunning { return }
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.record, mode: .measurement, options: [.duckOthers])
        try session.setActive(true)
        #endif
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw NSError(
                domain: "Sofuu.V2Mic", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "no microphone input is available"])
        }
        sampleRate = format.sampleRate
        var lastEmit: CFAbsoluteTime = 0
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            let now = CFAbsoluteTimeGetCurrent()
            guard now - lastEmit >= 0.05 else { return }   // ≤20 Hz
            lastEmit = now
            let level = Self.level(of: buffer)
            DispatchQueue.main.async { self.onLevel?(level) }
        }
        engine.prepare()
        try engine.start()
        isRunning = true
    }

    func stop() {
        if engine.isRunning {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        isRunning = false
        onLevel = nil
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(
            false, options: .notifyOthersOnDeactivation)
        #endif
    }

    private static func level(of buffer: AVAudioPCMBuffer) -> Float {
        guard let data = buffer.floatChannelData else { return 0 }
        let frames = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        guard frames > 0, channels > 0 else { return 0 }
        var sum: Float = 0
        for channel in 0..<channels {
            let samples = data[channel]
            for frame in 0..<frames {
                let value = samples[frame]
                sum += value * value
            }
        }
        let rms = sqrt(sum / Float(frames * channels))
        // Speech RMS sits around 0.01–0.2; scale it into the orb's 0…1 range.
        return min(1, max(0, rms * 4))
    }

    deinit {
        if engine.isRunning {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
    }
}
