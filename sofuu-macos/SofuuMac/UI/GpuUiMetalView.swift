// GpuUiMetalView.swift — embedded 120Hz Sofuu canvas over the `sofuu_ui_*` C ABI.
//
// PLAN-EMBEDDED-NATIVE-HOST-C-ABI Phase C3 (Mode A: zero-copy DrawList pull).
//
// The host owns the Metal device (MTKView), compiles the four ui shaders once,
// and every display-link tick calls `sofuu_ui_poll_draw_list`, uploads the flat
// instance arrays into ring buffers, and issues instanced draws in the exact
// order of `cmds[]`. When the engine reports `needs_next_frame == 0` the view
// pauses (0% GPU/CPU idle); the session's wake callback resumes it on the main
// queue when JS pushes a patch or input starts a spring.
//
// This file is shared verbatim by sofuu-macos and sofuu-ios (the platform
// adapters are behind `#if os(macOS)` / `#if os(iOS)`). Keep the two copies in
// sync; both compile into the app's default.metallib from `ui_shaders.metal`.
//
// The C surface is imported through the `Sofuu` Clang module. All session
// polling happens on the main/UI thread; `sofuu_ui_attach_runtime` must be
// called on the runtime's owning thread (see SofuuEngine.attachUISession).

#if os(macOS)
import AppKit
#else
import UIKit
#endif
import Metal
import MetalKit
import QuartzCore
import Sofuu
import SwiftUI

// ── Session configuration ────────────────────────────────────────────

/// C `sofuu_ui_wake_cb`: fires from any thread; the actual MTKView resume is
/// hopped to the main queue because MetalKit's paused flag is main-thread state.
private let gpuUiWakeCallback: sofuu_ui_wake_cb = { opaque in
    guard let opaque else { return }
    let view = Unmanaged<GpuUiMetalView>.fromOpaque(opaque).takeUnretainedValue()
    DispatchQueue.main.async {
        view.resumeRendering()
    }
}

// ── Ring buffer (one slot per in-flight frame) ───────────────────────

/// Three shared-storage buffers rotate per frame so the GPU can still be
/// reading frame N-1 while frame N is encoded. Capacity is retained; a steady
/// scene never allocates after the first few frames.
private final class BufferRing {
    private var buffers: [MTLBuffer?]
    private var capacities: [Int]

    init(slots: Int = 3) {
        buffers = Array(repeating: nil, count: slots)
        capacities = Array(repeating: 0, count: slots)
    }

    func upload<T>(_ pointer: UnsafePointer<T>?, count: Int, slot: Int, device: MTLDevice) -> MTLBuffer? {
        guard let pointer, count > 0 else { return nil }
        let bytes = count * MemoryLayout<T>.stride
        if buffers[slot] == nil || capacities[slot] < bytes {
            let length = max(bytes, 16)
            guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
                return nil
            }
            buffers[slot] = buffer
            capacities[slot] = length
        }
        guard let buffer = buffers[slot] else { return nil }
        buffer.contents().copyMemory(from: pointer, byteCount: bytes)
        return buffer
    }
}

// ── The view ─────────────────────────────────────────────────────────

public final class GpuUiMetalView: MTKView, MTKViewDelegate {
    // Session (owned by this view; the runtime only holds a Weak bridge).
    public private(set) var uiSession: OpaquePointer?
    private var attachedRuntime: OpaquePointer?

    // Config consumed by `commonInit`. Public so a SwiftUI wrapper can set
    // them in `GpuUiMetalView(frame:title:theme:)`.
    public var uiTitle: String = "Sofuu"
    public var uiTheme: String = "light"
    /// Extra top clearance for a transparent titlebar host, in points.
    public var topInsetOverride: CGFloat = 0

    /// Called on the UI thread whenever the logical viewport or its safe
    /// insets change. The embedded v2 host uses this to remount the shared
    /// `v2_ui` tree at the new size instead of leaving a stale scene.
    public var onViewport: ((CGSize, CGFloat, CGFloat) -> Void)?
    private var lastViewportSize: CGSize = .zero
    private var lastViewportTop: CGFloat = -1
    private var lastViewportBottom: CGFloat = -1

    // Metal state.
    private var commandQueue: MTLCommandQueue?
    private var quadPipeline: MTLRenderPipelineState?
    private var ribbonPipeline: MTLRenderPipelineState?
    private var strokePipeline: MTLRenderPipelineState?
    private var glyphPipeline: MTLRenderPipelineState?
    private var atlasTexture: MTLTexture?
    private var emojiTexture: MTLTexture?
    private var emojiRevision: UInt64 = 0
    private var atlasSampler: MTLSamplerState?
    private let quadRing = BufferRing()
    private let ribbonRing = BufferRing()
    private let strokeRing = BufferRing()
    private let glyphRing = BufferRing()
    private let clipRing = BufferRing()
    private var ringSlot = 0
    private var lastTime: CFTimeInterval = CACurrentMediaTime()
    private var loggedFailure = false

    // Touch/drag state (iOS).
    #if os(iOS)
    private var lastTouchPoint: CGPoint?
    #endif

    #if os(macOS)
    // NSTextInputClient composition state for CJK/IME keyboards.
    private var markedText = NSMutableAttributedString()
    private var markedSelectedRange = NSRange(location: 0, length: 0)
    // Cached NSAccessibilityElements; rebuilt only when the a11y JSON changes.
    private var a11yCacheJSON: String?
    private var a11yCache: [SofuuA11yElement] = []
    #else
    // Cached UIAccessibilityElements; rebuilt only when the a11y JSON changes.
    private var a11yCacheJSON: String?
    private var a11yCache: [SofuuUIA11yElement] = []
    #endif

    // MARK: Init

    public init(frame: CGRect, title: String = "Sofuu", theme: String = "light") {
        self.uiTitle = title
        self.uiTheme = theme
        super.init(frame: frame, device: MTLCreateSystemDefaultDevice())
        commonInit()
    }

    public required init(coder: NSCoder) {
        super.init(coder: coder)
        if device == nil { device = MTLCreateSystemDefaultDevice() }
        commonInit()
    }

    deinit {
        if let session = uiSession {
            _ = sofuu_ui_session_set_wake_cb(session, nil, nil)
            sofuu_ui_session_free(session)
        }
    }

    private func commonInit() {
        delegate = self
        colorPixelFormat = .bgra8Unorm
        framebufferOnly = true
        isPaused = true
        enableSetNeedsDisplay = false
        preferredFramesPerSecond = 120
        clearColor = MTLClearColorMake(0, 0, 0, 1)
        #if os(macOS)
        wantsLayer = true
        layer?.isOpaque = true
        #endif

        createSession()
        setupMetal()
        applySafeInsets()
        resumeRendering()
    }

    private func createSession() {
        var config: [String: Any] = ["title": uiTitle, "theme": uiTheme]
        config["auto_title"] = "Sofuu // \(uiTitle)"

        let json: String?
        if let data = try? JSONSerialization.data(withJSONObject: config) {
            json = String(data: data, encoding: .utf8)
        } else {
            json = nil
        }

        var error: UnsafeMutablePointer<CChar>?
        let created: OpaquePointer?
        if let json {
            created = json.withCString { sofuu_ui_session_new($0, &error) }
        } else {
            created = sofuu_ui_session_new(nil, &error)
        }
        if let error {
            NSLog("[sofuu-ui] session_new failed: %@", String(cString: error))
            sofuu_free(error)
        }
        guard let created else { return }
        uiSession = created
        _ = sofuu_ui_session_set_wake_cb(
            created,
            gpuUiWakeCallback,
            Unmanaged.passUnretained(self).toOpaque()
        )
    }

    // MARK: Metal setup

    private func setupMetal() {
        guard let device else {
            NSLog("[sofuu-ui] no Metal device")
            return
        }
        commandQueue = device.makeCommandQueue()

        guard let library = device.makeDefaultLibrary() else {
            NSLog("[sofuu-ui] default.metallib missing — add ui_shaders.metal to the target")
            return
        }

        func pipeline(vertex: String, fragment: String) -> MTLRenderPipelineState? {
            guard let vfn = library.makeFunction(name: vertex),
                  let ffn = library.makeFunction(name: fragment) else {
                NSLog("[sofuu-ui] shader function missing: %@ / %@", vertex, fragment)
                return nil
            }
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vfn
            descriptor.fragmentFunction = ffn
            descriptor.colorAttachments[0].pixelFormat = colorPixelFormat
            let attachment = descriptor.colorAttachments[0]!
            attachment.isBlendingEnabled = true
            attachment.rgbBlendOperation = .add
            attachment.alphaBlendOperation = .add
            attachment.sourceRGBBlendFactor = .one
            attachment.sourceAlphaBlendFactor = .one
            attachment.destinationRGBBlendFactor = .oneMinusSourceAlpha
            attachment.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            do {
                return try device.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                NSLog("[sofuu-ui] pipeline %@ failed: %@", vertex, String(describing: error))
                return nil
            }
        }

        quadPipeline = pipeline(vertex: "quad_vert", fragment: "quad_frag")
        ribbonPipeline = pipeline(vertex: "ribbon_vert", fragment: "ribbon_frag")
        strokePipeline = pipeline(vertex: "stroke_vert", fragment: "stroke_frag")
        glyphPipeline = pipeline(vertex: "glyph_vert", fragment: "glyph_frag")

        let sampler = MTLSamplerDescriptor()
        sampler.minFilter = .linear
        sampler.magFilter = .linear
        sampler.sAddressMode = .clampToEdge
        sampler.tAddressMode = .clampToEdge
        atlasSampler = device.makeSamplerState(descriptor: sampler)

        makeAtlasTexture(device: device)
        makeEmojiTexture(device: device)
    }

    private func makeAtlasTexture(device: MTLDevice) {
        guard let session = uiSession else { return }
        var pixels: UnsafePointer<UInt8>?
        var width: UInt32 = 0
        var height: UInt32 = 0
        var pxRange: Float = 0
        let rc = sofuu_ui_session_get_atlas(session, &pixels, &width, &height, &pxRange)
        guard rc == 0, let pixels, width > 0, height > 0 else {
            NSLog("[sofuu-ui] atlas unavailable (rc=%d)", rc)
            return
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm,
            width: Int(width),
            height: Int(height),
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else { return }
        texture.replace(
            region: MTLRegionMake2D(0, 0, Int(width), Int(height)),
            mipmapLevel: 0,
            withBytes: pixels,
            bytesPerRow: Int(width)
        )
        atlasTexture = texture
    }

    /// Upload the paged RGBA8 colour-emoji atlas (`flags` bit 0, page in bits
    /// 8+). With no pages, a 1x1 transparent layer keeps sampler index 1
    /// bound for every glyph draw.
    private func makeEmojiTexture(device: MTLDevice) {
        guard let session = uiSession else { return }
        let revision = sofuu_ui_session_emoji_revision(session)
        if revision == emojiRevision && emojiTexture != nil { return }
        var pixels: UnsafePointer<UInt8>?
        var width: UInt32 = 0
        var height: UInt32 = 0
        var layers: UInt32 = 0
        let rc = sofuu_ui_session_get_emoji_atlas(session, &pixels, &width, &height, &layers)
        guard rc == 0 else { return }
        let page = max(1, Int(width))
        let rows = max(1, Int(height))
        let depth = max(1, Int(layers))
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .rgba8Unorm
        descriptor.width = page
        descriptor.height = rows
        descriptor.arrayLength = depth
        descriptor.mipmapLevelCount = 1
        descriptor.usage = [.shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else { return }
        if layers > 0, let pixels {
            texture.replace(
                region: MTLRegionMake3D(0, 0, 0, page, rows, depth),
                mipmapLevel: 0,
                slice: 0,
                withBytes: pixels,
                bytesPerRow: page * 4,
                bytesPerImage: page * rows * 4
            )
        } else {
            let blank = [UInt8](repeating: 0, count: page * rows * 4)
            texture.replace(
                region: MTLRegionMake3D(0, 0, 0, page, rows, 1),
                mipmapLevel: 0,
                slice: 0,
                withBytes: blank,
                bytesPerRow: page * 4,
                bytesPerImage: page * rows * 4
            )
        }
        emojiTexture = texture
        emojiRevision = revision
    }

    // MARK: Runtime attachment

    /// Bind the engine runtime to this canvas. MUST run on the runtime's owning
    /// thread; `SofuuEngine.attachUISession` marshals it for you.
    public func attachRuntime(_ runtime: OpaquePointer) {
        guard let session = uiSession else { return }
        attachedRuntime = runtime
        let rc = sofuu_ui_attach_runtime(runtime, session)
        if rc != 0 {
            NSLog("[sofuu-ui] attach_runtime failed (rc=%d)", rc)
        } else {
            resumeRendering()
        }
    }

    /// Unbind without freeing either side. Must run on the runtime thread.
    public func detachRuntime() {
        guard let runtime = attachedRuntime else { return }
        _ = sofuu_ui_detach_runtime(runtime)
        attachedRuntime = nil
    }

    // MARK: Frame loop

    public func resumeRendering() {
        lastTime = CACurrentMediaTime()
        if isPaused {
            isPaused = false
        }
    }

    public func pauseRendering() {
        isPaused = true
    }

    #if os(macOS)
    public override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if window == nil {
            isPaused = true
        } else {
            applySafeInsets()
            resumeRendering()
        }
    }

    public override func layout() {
        super.layout()
        applySafeInsets()
    }
    #else
    public override func didMoveToWindow() {
        super.didMoveToWindow()
        if window == nil {
            isPaused = true
        } else {
            applySafeInsets()
            resumeRendering()
        }
    }

    public override func layoutSubviews() {
        super.layoutSubviews()
        applySafeInsets()
    }
    #endif

    private func applySafeInsets() {
        guard let session = uiSession else { return }
        #if os(macOS)
        let top = max(safeAreaInsets.top, topInsetOverride)
        let bottom = safeAreaInsets.bottom
        #else
        let top = max(safeAreaInsets.top, topInsetOverride)
        let bottom = safeAreaInsets.bottom
        #endif
        _ = sofuu_ui_session_set_safe_insets(session, Float(top), Float(bottom))
        let size = bounds.size
        if size.width > 1, size.height > 1,
           size != lastViewportSize || top != lastViewportTop || bottom != lastViewportBottom {
            lastViewportSize = size
            lastViewportTop = top
            lastViewportBottom = bottom
            onViewport?(size, top, bottom)
        }
        // The inset marks the scene dirty; resume a paused display link so
        // the reflow is actually compiled (keyboard/rotation while idle).
        resumeRendering()
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        // The next draw passes the logical bounds; nothing to cache here.
    }

    public func draw(in view: MTKView) {
        if let session = uiSession, let device,
           sofuu_ui_session_emoji_revision(session) != emojiRevision {
            makeEmojiTexture(device: device)
        }
        guard let session = uiSession,
              let device,
              let commandQueue,
              let quadPipeline,
              let ribbonPipeline,
              let strokePipeline,
              let glyphPipeline,
              let atlasTexture,
              let emojiTexture,
              let atlasSampler else {
            return
        }
        guard view.window != nil else {
            isPaused = true
            return
        }

        let now = CACurrentMediaTime()
        let dt = min(max(now - lastTime, 0), 0.25)
        lastTime = now

        let logical = view.bounds.size
        guard logical.width > 0, logical.height > 0 else { return }
        let scale = uiScale

        var drawList = SofuuUiDrawList()
        let rc = sofuu_ui_poll_draw_list(
            session,
            Float(dt),
            Float(logical.width),
            Float(logical.height),
            scale,
            &drawList
        )
        guard rc == 0, drawList.cmd_count > 0 else {
            if !loggedFailure {
                loggedFailure = true
                NSLog("[sofuu-ui] poll_draw_list rc=%d cmds=%u", rc, drawList.cmd_count)
            }
            return
        }

        guard let drawable = view.currentDrawable,
              let descriptor = view.currentRenderPassDescriptor,
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return
        }

        ringSlot = (ringSlot + 1) % 3
        let quads = quadRing.upload(drawList.quads, count: Int(drawList.quad_count), slot: ringSlot, device: device)
        let ribbons = ribbonRing.upload(drawList.ribbons, count: Int(drawList.ribbon_count), slot: ringSlot, device: device)
        let strokes = strokeRing.upload(drawList.strokes, count: Int(drawList.stroke_count), slot: ringSlot, device: device)
        let glyphs = glyphRing.upload(drawList.glyphs, count: Int(drawList.glyph_count), slot: ringSlot, device: device)
        let clips = clipRing.upload(drawList.clips, count: Int(drawList.clip_count), slot: ringSlot, device: device)

        var uniforms = drawList.uniforms
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<SofuuUiFrameUniforms>.size, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<SofuuUiFrameUniforms>.size, index: 0)
        if let clips {
            encoder.setFragmentBuffer(clips, offset: 0, index: 1)
        }
        encoder.setFragmentTexture(atlasTexture, index: 0)
        encoder.setFragmentSamplerState(atlasSampler, index: 0)
        encoder.setFragmentTexture(emojiTexture, index: 1)
        encoder.setFragmentSamplerState(atlasSampler, index: 1)

        guard let cmds = drawList.cmds else { return }
        for index in 0..<Int(drawList.cmd_count) {
            let cmd = cmds[index]
            switch cmd.kind {
            case 0: // quads
                guard let quads, cmd.count > 0 else { continue }
                encoder.setRenderPipelineState(quadPipeline)
                encoder.setVertexBuffer(
                    quads,
                    offset: Int(cmd.start) * MemoryLayout<SofuuUiQuadInstance>.stride,
                    index: 1
                )
                encoder.drawPrimitives(
                    type: .triangle,
                    vertexStart: 0,
                    vertexCount: 6,
                    instanceCount: Int(cmd.count)
                )
            case 1: // ribbons
                guard let ribbons, cmd.count > 0 else { continue }
                encoder.setRenderPipelineState(ribbonPipeline)
                encoder.setVertexBuffer(
                    ribbons,
                    offset: Int(cmd.start) * MemoryLayout<SofuuUiRibbonInstance>.stride,
                    index: 1
                )
                encoder.drawPrimitives(
                    type: .triangle,
                    vertexStart: 0,
                    vertexCount: 6,
                    instanceCount: Int(cmd.count)
                )
            case 2: // strokes
                guard let strokes, cmd.count > 0 else { continue }
                encoder.setRenderPipelineState(strokePipeline)
                encoder.setVertexBuffer(
                    strokes,
                    offset: Int(cmd.start) * MemoryLayout<SofuuUiStrokeInstance>.stride,
                    index: 1
                )
                encoder.drawPrimitives(
                    type: .triangle,
                    vertexStart: 0,
                    vertexCount: 6,
                    instanceCount: Int(cmd.count)
                )
            case 3: // glyphs
                guard let glyphs, cmd.count > 0 else { continue }
                encoder.setRenderPipelineState(glyphPipeline)
                encoder.setVertexBuffer(
                    glyphs,
                    offset: Int(cmd.start) * MemoryLayout<SofuuUiGlyphInstance>.stride,
                    index: 1
                )
                encoder.drawPrimitives(
                    type: .triangle,
                    vertexStart: 0,
                    vertexCount: 6,
                    instanceCount: Int(cmd.count)
                )
            default:
                continue
            }
        }

        encoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()

        // 0% idle: the wake callback (patch/input/spring) resumes the view.
        if drawList.needs_next_frame == 0 {
            isPaused = true
        }
    }

    // MARK: Input helpers

    /// Backing scale on the current platform. AppKit exposes it on the
    /// window (NSView has no `contentScaleFactor`); UIKit on the view.
    private var uiScale: Float {
        #if os(macOS)
        return Float(window?.backingScaleFactor ?? 2.0)
        #else
        return Float(contentScaleFactor)
        #endif
    }

    private func dispatchPointer(_ kind: UInt32, x: CGFloat, y: CGFloat, button: UInt32 = 0) {
        guard let session = uiSession else { return }
        var event = SofuuUiInputEvent()
        event.kind = kind
        event.x = Float(x)
        event.y = Float(y)
        event.scale_factor = uiScale
        event.button = button
        _ = sofuu_ui_dispatch_input(session, &event)
    }

    private func dispatchText(_ text: String) {
        guard let session = uiSession, !text.isEmpty else { return }
        text.withCString { pointer in
            var event = SofuuUiInputEvent()
            event.kind = UInt32(SOFUU_INPUT_TEXT_INPUT)
            event.text_utf8 = pointer
            event.scale_factor = uiScale
            _ = sofuu_ui_dispatch_input(session, &event)
        }
    }

    private func dispatchPreedit(_ text: String, cursor: Int) {
        guard let session = uiSession else { return }
        text.withCString { pointer in
            var event = SofuuUiInputEvent()
            event.kind = UInt32(SOFUU_INPUT_PREEDIT)
            event.text_utf8 = pointer
            event.cursor = UInt32(max(0, min(cursor, text.utf8.count)))
            event.scale_factor = uiScale
            _ = sofuu_ui_dispatch_input(session, &event)
        }
        resumeRendering()
    }

    private func dispatchKey(_ key: String, modifiers: UInt32 = 0) {
        guard let session = uiSession else { return }
        key.withCString { pointer in
            var event = SofuuUiInputEvent()
            event.kind = UInt32(SOFUU_INPUT_KEY_DOWN)
            event.modifiers = modifiers
            event.text_utf8 = pointer
            event.scale_factor = uiScale
            _ = sofuu_ui_dispatch_input(session, &event)
        }
    }

    private func dispatchScroll(x: CGFloat, y: CGFloat, dx: CGFloat, dy: CGFloat) {
        guard let session = uiSession else { return }
        var event = SofuuUiInputEvent()
        event.kind = UInt32(SOFUU_INPUT_SCROLL)
        event.x = Float(x)
        event.y = Float(y)
        event.dx = Float(dx)
        event.dy = Float(dy)
        event.scale_factor = uiScale
        _ = sofuu_ui_dispatch_input(session, &event)
    }

    #if os(macOS)
    // ── macOS adapters ───────────────────────────────────────────────

    public override var acceptsFirstResponder: Bool { true }

    public override func becomeFirstResponder() -> Bool { true }

    public override func updateTrackingAreas() {
        super.updateTrackingAreas()
        for area in trackingAreas { removeTrackingArea(area) }
        addTrackingArea(
            NSTrackingArea(
                rect: .zero,
                options: [.activeInKeyWindow, .mouseMoved, .inVisibleRect, .mouseEnteredAndExited],
                owner: self,
                userInfo: nil
            )
        )
    }

    private func logicalPoint(_ event: NSEvent) -> CGPoint {
        let point = convert(event.locationInWindow, from: nil)
        // AppKit is bottom-left; the Sofuu canvas is top-left (logical px).
        return CGPoint(x: point.x, y: bounds.height - point.y)
    }

    private func flags(_ event: NSEvent) -> UInt32 {
        var value: UInt32 = 0
        if event.modifierFlags.contains(.shift) { value |= 1 << 0 }
        if event.modifierFlags.contains(.control) { value |= 1 << 1 }
        if event.modifierFlags.contains(.option) { value |= 1 << 2 }
        if event.modifierFlags.contains(.command) { value |= 1 << 3 }
        return value
    }

    public override func mouseMoved(with event: NSEvent) {
        let p = logicalPoint(event)
        dispatchPointer(UInt32(SOFUU_INPUT_POINTER_MOVE), x: p.x, y: p.y)
    }

    public override func mouseDragged(with event: NSEvent) {
        let p = logicalPoint(event)
        dispatchPointer(UInt32(SOFUU_INPUT_POINTER_MOVE), x: p.x, y: p.y, button: 0)
    }

    public override func mouseDown(with event: NSEvent) {
        _ = window?.makeFirstResponder(self)
        let p = logicalPoint(event)
        dispatchPointer(UInt32(SOFUU_INPUT_POINTER_DOWN), x: p.x, y: p.y, button: 0)
    }

    public override func mouseUp(with event: NSEvent) {
        let p = logicalPoint(event)
        dispatchPointer(UInt32(SOFUU_INPUT_POINTER_UP), x: p.x, y: p.y, button: 0)
    }

    public override func scrollWheel(with event: NSEvent) {
        let p = logicalPoint(event)
        dispatchScroll(
            x: p.x,
            y: p.y,
            dx: event.scrollingDeltaX,
            dy: event.scrollingDeltaY
        )
    }

    public override func keyDown(with event: NSEvent) {
        let modifiers = flags(event)
        switch event.keyCode {
        case 51, 117:
            dispatchKey("Backspace", modifiers: modifiers)
        case 36, 76:
            dispatchKey("Enter", modifiers: modifiers)
        case 53:
            dispatchKey("Escape", modifiers: modifiers)
        case 123:
            dispatchKey("ArrowLeft", modifiers: modifiers)
        case 124:
            dispatchKey("ArrowRight", modifiers: modifiers)
        case 125:
            dispatchKey("ArrowDown", modifiers: modifiers)
        case 126:
            dispatchKey("ArrowUp", modifiers: modifiers)
        default:
            // Route printable/IME input through AppKit's text input system so
            // marked text (Japanese/Chinese/Korean composition) works. The
            // engine appends commits only while an Input is focused.
            if event.modifierFlags.contains(.command) || event.modifierFlags.contains(.control) {
                super.keyDown(with: event)
            } else {
                interpretKeyEvents([event])
            }
        }
    }

    // ── macOS accessibility (NSAccessibility) ────────────────────────

    public override func isAccessibilityElement() -> Bool { false }

    public override func accessibilityRole() -> NSAccessibility.Role? { .group }

    public override func accessibilityLabel() -> String? { uiTitle }

    public override func accessibilityChildren() -> [Any]? { a11yChildren() }

    // ── iOS accessibility (UIAccessibility) ──────────────────────────

    #else
    // ── iOS adapters ─────────────────────────────────────────────────

    public override var canBecomeFirstResponder: Bool { true }

    public override var accessibilityElements: [Any]? {
        get { uiA11yChildren() }
        set { _ = newValue }
    }

    public override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let touch = touches.first else { return }
        let p = touch.location(in: self)
        lastTouchPoint = p
        _ = becomeFirstResponder()
        dispatchPointer(UInt32(SOFUU_INPUT_POINTER_DOWN), x: p.x, y: p.y)
    }

    public override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let touch = touches.first, let previous = lastTouchPoint else { return }
        let p = touch.location(in: self)
        dispatchPointer(UInt32(SOFUU_INPUT_POINTER_MOVE), x: p.x, y: p.y)
        // A vertical drag is a scroll gesture when it lands on a scroll
        // container or plot; the engine hit-tests and ignores it elsewhere.
        let dy = p.y - previous.y
        if abs(dy) > 0.5 {
            dispatchScroll(x: p.x, y: p.y, dx: 0, dy: dy)
        }
        lastTouchPoint = p
    }

    public override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let touch = touches.first else { return }
        let p = touch.location(in: self)
        dispatchPointer(UInt32(SOFUU_INPUT_POINTER_UP), x: p.x, y: p.y)
        lastTouchPoint = nil
    }

    public override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let touch = touches.first else { return }
        let p = touch.location(in: self)
        dispatchPointer(UInt32(SOFUU_INPUT_POINTER_UP), x: p.x, y: p.y)
        lastTouchPoint = nil
    }
    #endif
}

// ── UIKeyInput (iOS soft keyboard) ───────────────────────────────────

#if os(iOS)
extension GpuUiMetalView: UIKeyInput {
    public var hasText: Bool { true }

    public func insertText(_ text: String) {
        dispatchText(text)
    }

    public func deleteBackward() {
        dispatchKey("Backspace")
    }
}
#endif

// ── Accessibility tree (C ABI → native elements) ────────────────────

/// Mirrors `sofuu_ui::a11y::A11yNode`. Rects are logical pixels with a
/// top-left origin, matching the painted canvas.
private struct SofuuA11yNode: Decodable {
    let id: String
    let role: String
    let label: String
    let value: String?
    let hint: String?
    let rect: [Double]
    let inputType: String?
    let enabled: Bool
    let focusable: Bool
    let focused: Bool
    let caret: Int?
    let selection: [Int]?
    let preedit: String?
    let secure: Bool
    let children: [SofuuA11yNode]?

    enum CodingKeys: String, CodingKey {
        case id, role, label, value, hint, rect, enabled, focusable, focused
        case caret, selection, preedit, secure, children
        case inputType = "input_type"
    }
}

private func sofuuA11yTree(_ session: OpaquePointer?) -> SofuuA11yNode? {
    guard let session else { return nil }
    var out: UnsafeMutablePointer<CChar>?
    guard sofuu_ui_a11y_json(session, &out) == 0, let out else { return nil }
    defer { sofuu_free(out) }
    let json = String(cString: out)
    guard let data = json.data(using: .utf8) else { return nil }
    return try? JSONDecoder().decode(SofuuA11yNode.self, from: data)
}

private func sofuuA11yJSON(_ session: OpaquePointer?) -> String? {
    guard let session else { return nil }
    var out: UnsafeMutablePointer<CChar>?
    guard sofuu_ui_a11y_json(session, &out) == 0, let out else { return nil }
    defer { sofuu_free(out) }
    return String(cString: out)
}

private func sofuuCaretRect(_ session: OpaquePointer?) -> [Float]? {
    guard let session else { return nil }
    var rect = [Float](repeating: 0, count: 4)
    let rc = rect.withUnsafeMutableBufferPointer { buf in
        sofuu_ui_focused_caret_rect(session, buf.baseAddress)
    }
    return rc == 0 ? rect : nil
}

private func flattenA11y(_ node: SofuuA11yNode, into out: inout [SofuuA11yNode]) {
    out.append(node)
    for child in node.children ?? [] { flattenA11y(child, into: &out) }
}

#if os(macOS)
/// One screen-reader element backed by a Sofuu node. Press actions replay a
/// pointer click inside the engine, so VoiceOver can activate the same code
/// path a touch does without OS-wide event injection.
private final class SofuuA11yElement: NSAccessibilityElement {
    var onPress: (() -> Void)?

    override func accessibilityPerformPress() -> Bool {
        guard let onPress else { return false }
        onPress()
        return true
    }
}

private func sofuuA11yRole(_ role: String) -> NSAccessibility.Role {
    switch role {
    case "button": return .button
    case "text_field": return .textField
    case "text_area": return .textArea
    case "slider": return .slider
    case "image": return .image
    case "static_text", "text": return .staticText
    case "link": return .link
    case "switch", "checkbox": return .checkBox
    case "radio": return .radioButton
    case "select", "dropdown": return .popUpButton
    case "table": return .table
    case "list": return .list
    case "progress": return .progressIndicator
    case "tab_group": return .tabGroup
    default: return .group
    }
}

extension GpuUiMetalView {
    /// Screen coordinates for a top-left logical rect inside this view.
    private func screenRect(_ r: [Double]) -> NSRect {
        guard r.count >= 4 else { return .zero }
        let local = NSRect(
            x: CGFloat(r[0]),
            y: bounds.height - CGFloat(r[1]) - CGFloat(r[3]),
            width: CGFloat(r[2]),
            height: CGFloat(r[3])
        )
        let inWindow = convert(local, to: nil)
        return window?.convertToScreen(inWindow) ?? inWindow
    }

    func a11yChildren() -> [Any]? {
        guard let session = uiSession, let json = sofuuA11yJSON(session) else { return nil }
        if json != a11yCacheJSON, let tree = sofuuA11yTree(session) {
            a11yCacheJSON = json
            var nodes: [SofuuA11yNode] = []
            flattenA11y(tree, into: &nodes)
            a11yCache = nodes.filter { $0.role != "group" || $0.focusable }.map { node in
                let element = SofuuA11yElement()
                element.setAccessibilityRole(sofuuA11yRole(node.role))
                element.setAccessibilityLabel(node.label.isEmpty ? node.id : node.label)
                if let value = node.value, !value.isEmpty {
                    element.setAccessibilityValue(value)
                }
                if let hint = node.hint, !hint.isEmpty {
                    element.setAccessibilityHelp(hint)
                }
                element.setAccessibilityFrame(screenRect(node.rect))
                element.setAccessibilityEnabled(node.enabled)
                element.setAccessibilityFocused(node.focused)
                element.setAccessibilityParent(self)
                if node.focusable {
                    element.onPress = { [weak self] in
                        guard let self else { return }
                        let x = CGFloat(node.rect[0] + node.rect[2] / 2)
                        let y = CGFloat(node.rect[1] + node.rect[3] / 2)
                        self.dispatchPointer(UInt32(SOFUU_INPUT_POINTER_DOWN), x: x, y: y)
                        self.dispatchPointer(UInt32(SOFUU_INPUT_POINTER_UP), x: x, y: y)
                        self.resumeRendering()
                    }
                }
                return element
            }
        }
        return a11yCache
    }
}

// ── NSTextInputClient (macOS IME) ────────────────────────────────────

extension GpuUiMetalView: NSTextInputClient {
    public func insertText(_ string: Any, replacementRange: NSRange) {
        let text = (string as? NSAttributedString)?.string ?? (string as? String) ?? ""
        if hasMarkedText() {
            markedText = NSMutableAttributedString()
            markedSelectedRange = NSRange(location: 0, length: 0)
            dispatchPreedit("", cursor: 0)
        }
        if !text.isEmpty { dispatchText(text) }
    }

    public func setMarkedText(_ string: Any, selectedRange: NSRange, replacementRange: NSRange) {
        let text = (string as? NSAttributedString)?.string ?? (string as? String) ?? ""
        markedText = NSMutableAttributedString(string: text)
        markedSelectedRange = selectedRange
        dispatchPreedit(text, cursor: utf8Cursor(text, selectedRange.location))
    }

    public func unmarkText() {
        markedText = NSMutableAttributedString()
        markedSelectedRange = NSRange(location: 0, length: 0)
        dispatchPreedit("", cursor: 0)
    }

    public func selectedRange() -> NSRange {
        if hasMarkedText() { return markedSelectedRange }
        guard let rect = sofuuCaretRect(uiSession) else { return NSRange(location: NSNotFound, length: 0) }
        _ = rect
        return NSRange(location: 0, length: 0)
    }

    public func markedRange() -> NSRange {
        hasMarkedText()
            ? NSRange(location: 0, length: markedText.length)
            : NSRange(location: NSNotFound, length: 0)
    }

    public func hasMarkedText() -> Bool { markedText.length > 0 }

    public func attributedSubstring(forProposedRange range: NSRange,
                                     actualRange: NSRangePointer?) -> NSAttributedString? {
        guard hasMarkedText(), range.location != NSNotFound else { return nil }
        let clamped = NSIntersectionRange(range, NSRange(location: 0, length: markedText.length))
        actualRange?.pointee = clamped
        return markedText.attributedSubstring(from: clamped)
    }

    public func validAttributesForMarkedText() -> [NSAttributedString.Key] { [] }

    public func firstRect(forCharacterRange range: NSRange,
                          actualRange: NSRangePointer?) -> NSRect {
        actualRange?.pointee = markedRange()
        guard let r = sofuuCaretRect(uiSession) else { return .zero }
        let caret = screenRect([Double(r[0]), Double(r[1]), Double(max(r[2], 1)), Double(max(r[3], 1))])
        return caret
    }

    public func characterIndex(for point: NSPoint) -> Int { NSNotFound }

    private func utf8Cursor(_ text: String, _ utf16Offset: Int) -> Int {
        let units = Array(text.utf16)
        let clamped = min(max(utf16Offset, 0), units.count)
        return String(decoding: units[0..<clamped], as: UTF16.self).utf8.count
    }
}
#else
/// One VoiceOver element backed by a Sofuu node.
private final class SofuuUIA11yElement: UIAccessibilityElement {
    var onActivate: (() -> Void)?

    override func accessibilityActivate() -> Bool {
        guard let onActivate else { return false }
        onActivate()
        return true
    }
}

extension GpuUiMetalView {
    func uiA11yChildren() -> [Any]? {
        guard let session = uiSession, let json = sofuuA11yJSON(session) else { return nil }
        if json != a11yCacheJSON, let tree = sofuuA11yTree(session) {
            a11yCacheJSON = json
            var nodes: [SofuuA11yNode] = []
            flattenA11y(tree, into: &nodes)
            a11yCache = nodes.filter { $0.role != "group" || $0.focusable }.map { node in
                let element = SofuuUIA11yElement(accessibilityContainer: self)
                element.accessibilityLabel = node.label.isEmpty ? node.id : node.label
                element.accessibilityFrameInContainerSpace = CGRect(
                    x: node.rect[0],
                    y: node.rect[1],
                    width: node.rect[2],
                    height: node.rect[3]
                )
                element.accessibilityValue = node.value
                element.accessibilityHint = node.hint
                element.accessibilityTraits = node.focusable ? .button : .staticText
                if node.role == "text_field" || node.role == "text_area" {
                    element.accessibilityTraits.insert(.updatesFrequently)
                }
                if node.focused { element.accessibilityTraits.insert(.selected) }
                if node.focusable {
                    element.onActivate = { [weak self] in
                        guard let self else { return }
                        let x = CGFloat(node.rect[0] + node.rect[2] / 2)
                        let y = CGFloat(node.rect[1] + node.rect[3] / 2)
                        self.dispatchPointer(UInt32(SOFUU_INPUT_POINTER_DOWN), x: x, y: y)
                        self.dispatchPointer(UInt32(SOFUU_INPUT_POINTER_UP), x: x, y: y)
                        self.resumeRendering()
                    }
                }
                return element
            }
        }
        return a11yCache
    }
}

// ── UITextInput composition ──────────────────────────────────────────

extension GpuUiMetalView {
    func setMarkedText(_ text: String, selectedRange: NSRange) {
        let units = Array(text.utf16)
        let clamped = min(max(selectedRange.location, 0), units.count)
        let cursor = String(decoding: units[0..<clamped], as: UTF16.self).utf8.count
        dispatchPreedit(text, cursor: cursor)
    }

    func unmarkText() {
        dispatchPreedit("", cursor: 0)
    }
}
#endif

// ── SwiftUI wrappers ─────────────────────────────────────────────────

#if os(macOS)
/// Drop-in AppKit canvas. Attach the engine runtime from its worker thread:
///     canvas.onReady = { view in store.engine.attachUISession(view.uiSession) }
public struct GpuUiCanvas: NSViewRepresentable {
    public var title: String
    public var theme: String
    public var topInset: CGFloat
    public var onReady: ((GpuUiMetalView) -> Void)?

    public init(
        title: String = "Sofuu",
        theme: String = "light",
        topInset: CGFloat = 0,
        onReady: ((GpuUiMetalView) -> Void)? = nil
    ) {
        self.title = title
        self.theme = theme
        self.topInset = topInset
        self.onReady = onReady
    }

    public func makeNSView(context: Context) -> GpuUiMetalView {
        let view = GpuUiMetalView(frame: .zero, title: title, theme: theme)
        view.topInsetOverride = topInset
        onReady?(view)
        return view
    }

    public func updateNSView(_ nsView: GpuUiMetalView, context: Context) {}
}
#else
/// Drop-in UIKit canvas for a SwiftUI screen or a UIKit view controller.
public struct GpuUiCanvas: UIViewRepresentable {
    public var title: String
    public var theme: String
    public var topInset: CGFloat
    public var onReady: ((GpuUiMetalView) -> Void)?

    public init(
        title: String = "Sofuu",
        theme: String = "light",
        topInset: CGFloat = 0,
        onReady: ((GpuUiMetalView) -> Void)? = nil
    ) {
        self.title = title
        self.theme = theme
        self.topInset = topInset
        self.onReady = onReady
    }

    public func makeUIView(context: Context) -> GpuUiMetalView {
        let view = GpuUiMetalView(frame: .zero, title: title, theme: theme)
        view.topInsetOverride = topInset
        onReady?(view)
        return view
    }

    public func updateUIView(_ uiView: GpuUiMetalView, context: Context) {}
}
#endif
