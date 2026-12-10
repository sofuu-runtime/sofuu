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
// Ported actions: file.pick/file.save, clipboard.read/write, settings.get/set
// (non-secret UserDefaults only), device.info, mic.start/mic.stop
// (+ voice_amplitude events), notify, models.listLocal, memory.status and the
// R7-gated http.request/lan.request pair. Anonymous actions still answer
// `E_HOST_UNKNOWN` rather than inventing a result.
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
    private var pendingSaveID: String?
    private var pendingSaveTemp: URL?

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
        case "file.save":
            saveFile(request)
        case "clipboard.read", "clipboard.get", "device.readclipboard":
            readClipboard(request)
        case "clipboard.write", "clipboard.set", "device.copyclipboard":
            writeClipboard(request)
        case "settings.get":
            getSettings(request)
        case "settings.set":
            setSettings(request)
        case "device.info":
            deviceInfo(request)
        case "http.request":
            httpRequest(request, lanOnly: false)
        case "lan.request":
            httpRequest(request, lanOnly: true)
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
            if let temp = pendingSaveTemp {
                try? FileManager.default.removeItem(at: temp.deletingLastPathComponent())
            }
            pendingSaveID = nil
            pendingSaveTemp = nil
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

    // ── file.save ───────────────────────────────────────────────────

    /// Save a UTF-8 text payload through the platform save panel. Cancelling
    /// is an `ok:true, cancelled:true` envelope (the same shape Android's
    /// SAF writer returns), not an error the screen has to special-case.
    private func saveFile(_ request: V2HostRequest) {
        let rawName = request.args.optString("name", "sofuu.txt")
        let safeName = (rawName as NSString).lastPathComponent
        let name = safeName.isEmpty ? "sofuu.txt" : safeName
        let text = request.args.optString("text", "")

        #if os(macOS)
        let panel = NSSavePanel()
        panel.nameFieldStringValue = name
        panel.canCreateDirectories = true
        panel.begin { [weak self] response in
            guard let self else { return }
            guard response == .OK, let url = panel.url else {
                self.resolve(request.id, [
                    "ok": true,
                    "cancelled": true,
                    "name": name,
                ])
                return
            }
            do {
                try text.write(to: url, atomically: true, encoding: .utf8)
                self.resolve(request.id, [
                    "ok": true,
                    "path": url.path,
                    "name": url.lastPathComponent,
                    "cancelled": false,
                ])
            } catch {
                self.resolve(request.id, [
                    "ok": false,
                    "code": "E_FILE_WRITE",
                    "message": String(describing: error),
                ])
            }
        }
        #else
        if pendingSaveID != nil || pendingPickID != nil {
            resolve(request.id, [
                "ok": false,
                "code": "E_FILE_SAVE_BUSY",
                "message": "a document picker is already open",
            ])
            return
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("sofuu-save-\(UUID().uuidString)", isDirectory: true)
        let temp = directory.appendingPathComponent(name)
        do {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            try text.write(to: temp, atomically: true, encoding: .utf8)
        } catch {
            resolve(request.id, [
                "ok": false,
                "code": "E_FILE_WRITE",
                "message": String(describing: error),
            ])
            return
        }
        let picker = UIDocumentPickerViewController(
            forExporting: [temp], asCopy: true)
        picker.delegate = self
        pendingSaveID = request.id
        pendingSaveTemp = temp
        present(picker, requestID: request.id)
        #endif
    }

    // ── clipboard ───────────────────────────────────────────────────

    private func readClipboard(_ request: V2HostRequest) {
        #if os(macOS)
        let text = NSPasteboard.general.string(forType: .string) ?? ""
        #else
        let text = UIPasteboard.general.string ?? ""
        #endif
        resolve(request.id, ["ok": true, "text": text])
    }

    private func writeClipboard(_ request: V2HostRequest) {
        let text = request.args.optString("text", "")
        #if os(macOS)
        let board = NSPasteboard.general
        board.clearContents()
        guard board.setString(text, forType: .string) else {
            resolve(request.id, [
                "ok": false,
                "code": "E_CLIPBOARD",
                "message": "NSPasteboard rejected the write",
            ])
            return
        }
        #else
        UIPasteboard.general.string = text
        #endif
        resolve(request.id, [
            "ok": true,
            "bytes": text.lengthOfBytes(using: .utf8),
        ])
    }

    // ── settings ────────────────────────────────────────────────────
    //
    // UserDefaults is for non-secret UI preferences only. Anything that looks
    // like a credential is refused so it cannot silently land in a plist; the
    // Keychain remains the one secret store.

    private static let settingsKey = "sofuu.v2.settings"

    private func storedSettings() -> JSONObject {
        UserDefaults.standard.dictionary(forKey: Self.settingsKey) ?? [:]
    }

    private func isSecretKey(_ key: String) -> Bool {
        let lowered = key.lowercased()
        return ["secret", "token", "password", "passwd", "api_key", "apikey",
                "private_key", "credential"].contains { lowered.contains($0) }
    }

    private func getSettings(_ request: V2HostRequest) {
        resolve(request.id, ["ok": true, "settings": storedSettings()])
    }

    private func setSettings(_ request: V2HostRequest) {
        var incoming: JSONObject = [:]
        if let values = request.args.optObject("settings") {
            incoming.merge(values) { _, new in new }
        }
        let key = request.args.optString("key", "")
        if !key.isEmpty {
            incoming[key] = request.args["value"] ?? ""
        }
        if let secret = incoming.keys.first(where: isSecretKey) {
            resolve(request.id, [
                "ok": false,
                "code": "E_SETTINGS_SECRET",
                "message": "\(secret) is a secret; use the Keychain store",
            ])
            return
        }
        var merged = storedSettings()
        merged.merge(incoming) { _, new in new }
        UserDefaults.standard.set(merged, forKey: Self.settingsKey)
        resolve(request.id, ["ok": true, "count": incoming.count])
    }

    // ── device.info ─────────────────────────────────────────────────

    private func deviceInfo(_ request: V2HostRequest) {
        var info: JSONObject = [
            "host": hostName,
            "arch": hardwareArch(),
        ]
        #if os(macOS)
        let os = ProcessInfo.processInfo.operatingSystemVersion
        info["model"] = hardwareModel()
        info["os"] = "macOS"
        info["osVersion"] = "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)"
        let screen = NSScreen.main
        info["scale"] = screen?.backingScaleFactor ?? 1.0
        let window = NSApplication.shared.mainWindow ?? NSApplication.shared.windows.first
        let size = window?.contentView?.bounds.size ?? screen?.frame.size ?? .zero
        info["width"] = Double(size.width)
        info["height"] = Double(size.height)
        #else
        let device = UIDevice.current
        let screen = UIApplication.shared.connectedScenes
            .compactMap { ($0 as? UIWindowScene)?.screen }
            .first
        info["model"] = "\(device.model) (\(hardwareModel()))"
        info["os"] = device.systemName
        info["osVersion"] = device.systemVersion
        info["scale"] = screen?.scale ?? 1.0
        info["width"] = Double(screen?.bounds.width ?? 0)
        info["height"] = Double(screen?.bounds.height ?? 0)
        #endif
        resolve(request.id, ["ok": true].merging(info) { _, new in new })
    }

    private var hostName: String {
        #if os(macOS)
        return "macos"
        #else
        return "ios"
        #endif
    }

    private func hardwareArch() -> String {
        #if arch(arm64)
        return "arm64"
        #elseif arch(x86_64)
        return "x86_64"
        #else
        return "unknown"
        #endif
    }

    private func hardwareModel() -> String {
        var size = 0
        guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 0 else {
            return "unknown"
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname("hw.model", &buffer, &size, nil, 0) == 0 else {
            return "unknown"
        }
        return String(cString: buffer)
    }

    // ── http.request / lan.request ──────────────────────────────────

    private struct HTTPPlan {
        let request: V2HostRequest
        let url: URL
        let host: String
    }

    private func httpRequest(_ request: V2HostRequest, lanOnly: Bool) {
        let raw = request.args.optString("url", "")
        guard let url = URL(string: raw), let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = url.host, !host.isEmpty else {
            resolve(request.id, [
                "ok": false,
                "code": "E_INVALID_ARG",
                "message": "http.request needs an http(s) url",
            ])
            return
        }
        if lanOnly {
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                let privateHost = Self.isPrivateLANHost(host)
                DispatchQueue.main.async {
                    guard let self else { return }
                    if privateHost {
                        self.gateHTTP(HTTPPlan(request: request, url: url, host: host))
                    } else {
                        self.resolve(request.id, [
                            "ok": false,
                            "code": "E_CAP_DENIED",
                            "message": "lan.request only reaches private/LAN addresses",
                        ])
                    }
                }
            }
        } else {
            gateHTTP(HTTPPlan(request: request, url: url, host: host))
        }
    }

    /// R7 first: the same `net.fetch` request the Rust emulator host builds.
    private func gateHTTP(_ plan: HTTPPlan) {
        guard let engine else {
            resolve(plan.request.id, [
                "ok": false,
                "code": "E_HOST_UNAVAILABLE",
                "message": "engine is not attached",
            ])
            return
        }
        let policy: JSONObject = [
            "op": "net.fetch",
            "host": plan.host,
            "url": plan.url.absoluteString,
        ]
        engine.evaluateV2HostPolicy(jsonEncode(policy)) { [weak self] denied, reason in
            guard let self else { return }
            if denied {
                self.resolve(plan.request.id, [
                    "ok": false,
                    "code": "E_POLICY_DENIED",
                    "message": reason.isEmpty ? "denied by policy" : reason,
                ])
                return
            }
            self.sendHTTP(plan)
        }
    }

    private func sendHTTP(_ plan: HTTPPlan) {
        let args = plan.request.args
        var urlRequest = URLRequest(url: plan.url)
        urlRequest.httpMethod = args.optString("method", "GET").uppercased()
        let timeout = args.optInt("timeoutMs", 10_000)
        urlRequest.timeoutInterval = Double(timeout > 0 ? timeout : 10_000) / 1000.0
        if let headers = args.optObject("headers") {
            for (key, value) in headers {
                if let text = value as? String {
                    urlRequest.setValue(text, forHTTPHeaderField: key)
                }
            }
        }
        if let json = args["json"], JSONSerialization.isValidJSONObject(json) {
            urlRequest.httpBody = try? JSONSerialization.data(withJSONObject: json)
            urlRequest.setValue("application/json", forHTTPHeaderField: "content-type")
        } else if let body = args["body"] as? String, !body.isEmpty {
            urlRequest.httpBody = Data(body.utf8)
        }

        URLSession.shared.dataTask(with: urlRequest) { [weak self] data, response, error in
            DispatchQueue.main.async {
                guard let self else { return }
                if let error {
                    self.resolve(plan.request.id, [
                        "ok": false,
                        "code": "E_NETWORK",
                        "message": String(describing: error),
                    ])
                    return
                }
                let http = response as? HTTPURLResponse
                let status = http?.statusCode ?? 0
                let bytes = data ?? Data()
                let text = String(decoding: bytes.prefix(2 * 1024 * 1024), as: UTF8.self)
                var envelope: JSONObject = [
                    "ok": (200..<300).contains(status),
                    "status": status,
                    "url": plan.url.absoluteString,
                    "body": text,
                    "headers": ["content-type": http?.value(forHTTPHeaderField: "content-type") ?? ""],
                ]
                if !(200..<300).contains(status) {
                    envelope["code"] = "E_HTTP_\(status)"
                }
                self.resolve(plan.request.id, envelope)
            }
        }.resume()
    }

    /// `lan.request` must not become a public-internet proxy. Hostnames are
    /// resolved and every answer must be loopback, link-local or RFC1918/
    /// ULA; `.local` names are accepted for mDNS peers on the LAN.
    nonisolated private static func isPrivateLANHost(_ host: String) -> Bool {
        let lowered = host.lowercased()
        if lowered == "localhost" || lowered.hasSuffix(".local") { return true }
        var hints = addrinfo()
        hints.ai_family = AF_UNSPEC
        hints.ai_socktype = SOCK_STREAM
        var result: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(host, nil, &hints, &result) == 0, let first = result else {
            return false
        }
        defer { freeaddrinfo(first) }
        var cursor: UnsafeMutablePointer<addrinfo>? = first
        while let entry = cursor {
            if let address = entry.pointee.ai_addr {
                switch Int32(address.pointee.sa_family) {
                case AF_INET:
                    let raw = address.withMemoryRebound(to: sockaddr_in.self, capacity: 1) {
                        UInt32(bigEndian: $0.pointee.sin_addr.s_addr)
                    }
                    if (raw & 0xFF00_0000) == 0x0A00_0000 ||   // 10/8
                       (raw & 0xFFF0_0000) == 0xAC10_0000 ||   // 172.16/12
                       (raw & 0xFFFF_0000) == 0xC0A8_0000 ||   // 192.168/16
                       (raw & 0xFF00_0000) == 0x7F00_0000 ||   // 127/8
                       (raw & 0xFFFF_0000) == 0xA9FE_0000 {    // 169.254/16
                        return true
                    }
                case AF_INET6:
                    let addr = address.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) {
                        $0.pointee.sin6_addr
                    }
                    var value = addr
                    let bytes = withUnsafeBytes(of: &value) { Array($0) }
                    if bytes.count == 16 {
                        if bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80 { return true }
                        if bytes[0] == 0xFC || bytes[0] == 0xFD { return true }
                        if bytes[0..<15].allSatisfy({ $0 == 0 }) && bytes[15] == 1 {
                            return true
                        }
                    }
                default:
                    break
                }
            }
            cursor = entry.pointee.ai_next
        }
        return false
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
    private func discardPendingSave() {
        if let temp = pendingSaveTemp {
            try? FileManager.default.removeItem(at: temp.deletingLastPathComponent())
        }
        pendingSaveTemp = nil
        pendingSaveID = nil
    }

    func documentPicker(
        _ controller: UIDocumentPickerViewController,
        didPickDocumentsAt urls: [URL]
    ) {
        if let id = pendingSaveID {
            discardPendingSave()
            guard let url = urls.first else {
                resolve(id, [
                    "ok": false,
                    "code": "E_FILE_WRITE",
                    "message": "the exporter returned no destination",
                ])
                return
            }
            resolve(id, [
                "ok": true,
                "path": url.path,
                "name": url.lastPathComponent,
                "cancelled": false,
            ])
            return
        }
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
        if let id = pendingSaveID {
            discardPendingSave()
            resolve(id, ["ok": true, "cancelled": true])
            return
        }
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
