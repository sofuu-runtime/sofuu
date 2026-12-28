// Direct macOS AppKit + CAMetalLayer + Metal 2D GPU compositor host.
// Zero wgpu, zero winit, zero WebView, zero third-party Objective-C wrappers.

#include <TargetConditionals.h>
#if TARGET_OS_OSX
#import <AppKit/AppKit.h>
#endif
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdint.h>
#include <string.h>

typedef enum {
    SOFUU_EV_POINTER_MOVE = 1,
    SOFUU_EV_POINTER_DOWN = 2,
    SOFUU_EV_POINTER_UP = 3,
    SOFUU_EV_SCROLL = 4,
    SOFUU_EV_RESIZE = 5,
    SOFUU_EV_CLOSE = 6,
    SOFUU_EV_KEY_DOWN = 7,
    SOFUU_EV_TEXT_CHAR = 8,
} SofuuEvKind;

typedef void (*SofuuEventCallback)(
    void* user_ctx,
    uint32_t kind,
    float x,
    float y,
    float a,
    float b,
    uint32_t u
);

typedef struct {
    float viewport_size[2];
    float atlas_size[2];
    float scale_factor;
    float time_sec;
    float _pad[2];
} SofuuFrameUniforms;

#if TARGET_OS_OSX

@class SofuuStripController;
@protocol SofuuStripActions <NSObject>
- (void)send:(NSString*)action;
- (void)toggleCollapse:(id)sender;
/// Design editing (enabled and not in Preview) captures the design hotkeys.
- (BOOL)designEditing;
@end
static id<SofuuStripActions> g_stripController = nil;

@interface SofuuMetalView : NSView
@property (nonatomic, assign) SofuuEventCallback callback;
@property (nonatomic, assign) void* userCtx;
@property (nonatomic, strong) NSTrackingArea* trackingArea;
@end

@implementation SofuuMetalView

+ (Class)layerClass {
    return [CAMetalLayer class];
}

- (CALayer*)makeBackingLayer {
    return [CAMetalLayer layer];
}

- (BOOL)wantsUpdateLayer {
    return YES;
}

- (BOOL)isFlipped {
    return YES;
}

- (BOOL)acceptsFirstResponder {
    return YES;
}

// A single click in a background emulator window is an app interaction, not
// just a window-activation click.
- (BOOL)acceptsFirstMouse:(NSEvent*)event {
    return YES;
}

- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    if (self.trackingArea != nil) {
        [self removeTrackingArea:self.trackingArea];
    }
    NSTrackingAreaOptions opts = NSTrackingMouseMoved | NSTrackingActiveAlways |
                                 NSTrackingInVisibleRect | NSTrackingMouseEnteredAndExited;
    self.trackingArea = [[NSTrackingArea alloc] initWithRect:self.bounds
                                                     options:opts
                                                       owner:self
                                                    userInfo:nil];
    [self addTrackingArea:self.trackingArea];
}

- (void)emitResize {
    if (!self.callback) return;
    CGSize sz = self.bounds.size;
    CGFloat scale = self.window ? self.window.backingScaleFactor : 1.0;
    if (scale < 1.0) scale = 1.0;
    CAMetalLayer* layer = (CAMetalLayer*)self.layer;
    layer.contentsScale = scale;
    layer.drawableSize = CGSizeMake(MAX(1.0, sz.width * scale), MAX(1.0, sz.height * scale));
    self.callback(self.userCtx, SOFUU_EV_RESIZE, (float)sz.width, (float)sz.height, (float)scale, 0.0f, 0);
}

- (void)setFrameSize:(NSSize)newSize {
    [super setFrameSize:newSize];
    [self emitResize];
}

- (void)viewDidChangeBackingProperties {
    [super viewDidChangeBackingProperties];
    [self emitResize];
}

- (void)mouseMoved:(NSEvent*)event {
    if (!self.callback) return;
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    self.callback(self.userCtx, SOFUU_EV_POINTER_MOVE, (float)p.x, (float)p.y, 0.0f, 0.0f, 0);
}

- (void)mouseDragged:(NSEvent*)event {
    [self mouseMoved:event];
}

// Pointer button + modifier bits travel in the event's `u` word (low bit is
// the button, bits 1.. are `InputEvent::PointerDown` modifier flags). Shift
// drives Design Mode multi-select without a second host event type.
static uint32_t SofuuPointerWord(NSEvent* event, uint32_t button) {
    uint32_t modifiers = 0;
    if ((event.modifierFlags & NSEventModifierFlagShift) != 0) modifiers |= 1u;
    return button | (modifiers << 1);
}

// The whole screen belongs to the emulated app: a click near the top must
// reach the app's own top bar. Window dragging lives on the strip background,
// which is the frameless window's title bar in this single-window model.
- (void)mouseDown:(NSEvent*)event {
    if (!self.callback) return;
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    self.callback(self.userCtx, SOFUU_EV_POINTER_DOWN, (float)p.x, (float)p.y, 0.0f, 0.0f,
                  SofuuPointerWord(event, 0));
}

- (void)mouseUp:(NSEvent*)event {
    if (!self.callback) return;
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    self.callback(self.userCtx, SOFUU_EV_POINTER_UP, (float)p.x, (float)p.y, 0.0f, 0.0f, 0);
}

- (void)rightMouseDown:(NSEvent*)event {
    if (!self.callback) return;
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    self.callback(self.userCtx, SOFUU_EV_POINTER_DOWN, (float)p.x, (float)p.y, 0.0f, 0.0f,
                  SofuuPointerWord(event, 1));
}

- (void)rightMouseUp:(NSEvent*)event {
    if (!self.callback) return;
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    self.callback(self.userCtx, SOFUU_EV_POINTER_UP, (float)p.x, (float)p.y, 0.0f, 0.0f, 1);
}

- (void)scrollWheel:(NSEvent*)event {
    if (!self.callback) return;
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    float dx = (float)event.scrollingDeltaX;
    float dy = (float)event.scrollingDeltaY;
    if (!event.hasPreciseScrollingDeltas) {
        dx *= 24.0f;
        dy *= 24.0f;
    }
    self.callback(self.userCtx, SOFUU_EV_SCROLL, (float)p.x, (float)p.y, dx, dy, 0);
}

- (void)keyDown:(NSEvent*)event {
    NSEventModifierFlags mods = event.modifierFlags;
    // Design mode owns the editing hotkeys before the app sees them. Preview
    // deliberately falls through so pointer and keyboard behavior match a
    // normal emulator run.
    if (g_stripController && g_stripController.designEditing) {
        BOOL cmd = (mods & NSEventModifierFlagCommand) != 0;
        BOOL shift = (mods & NSEventModifierFlagShift) != 0;
        BOOL alt = (mods & NSEventModifierFlagOption) != 0;
        NSString* key = event.charactersIgnoringModifiers.lowercaseString;
        if (cmd && !alt) {
            if ([key isEqualToString:@"s"]) { [g_stripController send:@"design:save"]; return; }
            if ([key isEqualToString:@"z"]) {
                [g_stripController send:shift ? @"design:redo" : @"design:undo"];
                return;
            }
            if ([key isEqualToString:@"l"]) { [g_stripController send:@"design:library"]; return; }
            if ([key isEqualToString:@"]"]) { [g_stripController send:@"design:reorder:1"]; return; }
            if ([key isEqualToString:@"["]) { [g_stripController send:@"design:reorder:-1"]; return; }
            if ([key isEqualToString:@"d"]) { [g_stripController send:@"design:duplicate"]; return; }
            if (shift && [key isEqualToString:@"h"]) {
                [g_stripController send:@"design:toggle_hidden"];
                return;
            }
        }
        if (!cmd && !alt) {
            if (shift && [key isEqualToString:@"g"]) { [g_stripController send:@"design:snap"]; return; }
            if (!shift && [key isEqualToString:@"g"]) { [g_stripController send:@"design:grid"]; return; }
            if (event.keyCode == 51 || event.keyCode == 117) {
                [g_stripController send:@"design:delete"];
                return;
            }
            if (event.keyCode == 53) { [g_stripController send:@"design:escape"]; return; }
            if (event.keyCode >= 123 && event.keyCode <= 126) {
                float step = shift ? 8.0f : 1.0f;
                float dx = 0.0f;
                float dy = 0.0f;
                if (event.keyCode == 123) dx = -step;
                if (event.keyCode == 124) dx = step;
                if (event.keyCode == 125) dy = step;
                if (event.keyCode == 126) dy = -step;
                [g_stripController send:[NSString stringWithFormat:
                    @"design:nudge:%g:%g", dx, dy]];
                return;
            }
        }
    }
    if ((mods & NSEventModifierFlagCommand) && g_stripController) {
        NSString* key = event.charactersIgnoringModifiers.lowercaseString;
        if ([key isEqualToString:@"."]) {
            [(id)g_stripController toggleCollapse:nil];
            return;
        }
        if ([key isEqualToString:@"1"]) { [(id)g_stripController send:@"platform:ios"]; return; }
        if ([key isEqualToString:@"2"]) { [(id)g_stripController send:@"platform:android"]; return; }
        if ([key isEqualToString:@"3"]) { [(id)g_stripController send:@"platform:macos"]; return; }
        if ([key isEqualToString:@"4"]) { [(id)g_stripController send:@"platform:windows"]; return; }
        if ([key isEqualToString:@"5"]) { [(id)g_stripController send:@"platform:linux"]; return; }
        if ([key isEqualToString:@"r"]) { [(id)g_stripController send:@"rotate"]; return; }
        if ([key isEqualToString:@"k"]) { [(id)g_stripController send:@"keyboard:toggle"]; return; }
        if ([key isEqualToString:@"t"]) { [(id)g_stripController send:@"theme:toggle"]; return; }
        if ([key isEqualToString:@"i"]) { [(id)g_stripController send:@"bounds:toggle"]; return; }
        if ([key isEqualToString:@"s"]) { [(id)g_stripController send:@"snapshot"]; return; }
    }
    if (!self.callback) return;
    self.callback(self.userCtx, SOFUU_EV_KEY_DOWN, 0.0f, 0.0f, 0.0f, 0.0f, (uint32_t)event.keyCode);
    if ((mods & (NSEventModifierFlagCommand | NSEventModifierFlagControl)) == 0) {
        NSString* chars = event.characters;
        NSUInteger n = chars.length;
        for (NSUInteger i = 0; i < n; i++) {
            unichar c = [chars characterAtIndex:i];
            if (c >= 0x20 && c != 0x7F && !(c >= 0xF700 && c <= 0xF8FF)) {
                self.callback(self.userCtx, SOFUU_EV_TEXT_CHAR, 0.0f, 0.0f, 0.0f, 0.0f, (uint32_t)c);
            }
        }
    }
}

@end

// ── D5: GPU design panel surface ───────────────────────────────────────────
//
// The design panel is an ordinary sofuu-ui DrawList rendered through the same
// Metal pipelines into a second CAMetalLayer inside the strip. It is not part
// of the app view, so audits and captures cannot see it. A click is forwarded
// as `panel:click:<x>:<y>`; the GPU loop hit-tests the panel engine and runs
// the same `design:*` routes as the native controls and the driver.
static void SofuuPanelNoopEvent(void* ctx, uint32_t kind, float a, float b,
                                float c, float d, uint32_t u) {
    (void)ctx; (void)kind; (void)a; (void)b; (void)c; (void)d; (void)u;
}

@interface SofuuPanelView : SofuuMetalView
@end

@implementation SofuuPanelView
- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    if (self) {
        // A non-null callback lets SofuuMetalView maintain drawableSize on
        // resize; panel pointer events are handled below, not by the app path.
        self.callback = SofuuPanelNoopEvent;
    }
    return self;
}

- (BOOL)acceptsFirstResponder {
    return NO;
}

- (BOOL)acceptsFirstMouse:(NSEvent*)event {
    return YES;
}

- (void)mouseDown:(NSEvent*)event {
}

- (void)rightMouseDown:(NSEvent*)event {
}

- (void)mouseDragged:(NSEvent*)event {
}

- (void)scrollWheel:(NSEvent*)event {
}

- (void)keyDown:(NSEvent*)event {
}

- (void)mouseUp:(NSEvent*)event {
    if (!g_stripController) return;
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    [(id)g_stripController send:[NSString stringWithFormat:
        @"panel:click:%g:%g", p.x, p.y]];
}
@end

@interface SofuuWindowDelegate : NSObject<NSWindowDelegate>
@property (nonatomic, assign) BOOL closed;
@property (nonatomic, assign) SofuuEventCallback callback;
@property (nonatomic, assign) void* userCtx;
@end

@implementation SofuuWindowDelegate
- (void)windowWillClose:(NSNotification*)notification {
    self.closed = YES;
    if (self.callback) {
        self.callback(self.userCtx, SOFUU_EV_CLOSE, 0.0f, 0.0f, 0.0f, 0.0f, 0);
    }
}
@end

// ── E6: attached emulator control strip (one window) ───────────────────────
//
// The strip is host chrome, but it lives in the same NSWindow as the simulated
// screen: a sibling subview beside (touch profiles) or above (desktop profiles)
// the exact device-sized Metal view. The window grows by the strip region plus a
// 2 pt gap; the screen subview never does. Nothing from the strip enters the app
// Scene/DrawList, so captures and audits cannot see it.

typedef void (*SofuuStripCallback)(void* user_ctx, const char* action);

static const CGFloat kSofuuStripWidth = 176.0;
static const CGFloat kSofuuDesignStripWidth = 208.0;
static const CGFloat kSofuuStripHeight = 404.0;
static const CGFloat kSofuuStripTopHeight = 44.0;
static const CGFloat kSofuuStripTopMinWidth = 1000.0;
static const CGFloat kSofuuStripCollapsed = 28.0;
static const CGFloat kSofuuStripGap = 2.0;

@interface SofuuStripView : NSView
@end

@implementation SofuuStripView
// The strip is the frameless window's title bar: dragging its background
// moves the single emulator window. The screen itself stays app-owned.
- (void)mouseDown:(NSEvent*)event {
    if (self.window) [self.window performWindowDragWithEvent:event];
}
@end

// The emulator is usually run beside a terminal; a single click on a strip
// control must act immediately instead of being swallowed by window
// activation the way a stock NSButton does.
@interface SofuuStripButton : NSButton
@end

@implementation SofuuStripButton
- (BOOL)acceptsFirstMouse:(NSEvent*)event {
    return YES;
}
@end

@interface SofuuStripPopup : NSPopUpButton
@end

@implementation SofuuStripPopup
- (BOOL)acceptsFirstMouse:(NSEvent*)event {
    return YES;
}
@end

@interface SofuuStripController : NSObject<SofuuStripActions>
@property (nonatomic, weak) NSWindow* mainWindow;
@property (nonatomic, weak) SofuuMetalView* screenView;
@property (nonatomic, strong) SofuuStripView* stripView;
@property (nonatomic, assign) NSSize screenSize;
@property (nonatomic, assign) BOOL stripOnTop;
@property (nonatomic, assign) SofuuStripCallback callback;
@property (nonatomic, assign) void* userCtx;
@property (nonatomic, assign) BOOL collapsed;
@property (nonatomic, assign) BOOL landscape;
@property (nonatomic, strong) NSStackView* stack;
@property (nonatomic, strong) NSArray<NSLayoutConstraint*>* horizontalConstraints;
@property (nonatomic, strong) NSArray<NSLayoutConstraint*>* verticalConstraints;
@property (nonatomic, strong) NSPopUpButton* platformPopup;
@property (nonatomic, strong) NSPopUpButton* devicePopup;
@property (nonatomic, strong) NSButton* collapseButton;
@property (nonatomic, strong) NSButton* collapsedButton;
@property (nonatomic, strong) NSButton* pauseButton;
@property (nonatomic, strong) NSButton* stepButton;
@property (nonatomic, assign) BOOL paused;
@property (nonatomic, assign) BOOL designEnabled;
@property (nonatomic, assign) BOOL designPreview;
@property (nonatomic, strong) SofuuPanelView* panelView;
@property (nonatomic, strong) NSLayoutConstraint* panelHeight;
@property (nonatomic, strong) NSButton* designToggleButton;
@property (nonatomic, strong) NSStackView* designBox;
@property (nonatomic, strong) NSSegmentedControl* designModeControl;
@property (nonatomic, strong) NSButton* designSaveButton;
@property (nonatomic, strong) NSButton* designReloadButton;
@property (nonatomic, strong) NSButton* designRevertButton;
@property (nonatomic, strong) NSButton* designUndoButton;
@property (nonatomic, strong) NSButton* designRedoButton;
@property (nonatomic, strong) NSButton* designGridButton;
@property (nonatomic, strong) NSButton* designSnapButton;
@property (nonatomic, strong) NSButton* designGuidesButton;
@property (nonatomic, strong) NSPopUpButton* designStepPopup;
@property (nonatomic, strong) NSButton* designLibraryButton;
@property (nonatomic, strong) NSButton* designDuplicateButton;
@property (nonatomic, strong) NSButton* designPruneButton;
@property (nonatomic, strong) NSButton* designAutosaveButton;
@property (nonatomic, strong) NSTextField* designStatusLabel;
@property (nonatomic, strong) NSTextField* designSelectionLabel;
@property (nonatomic, strong) NSTextField* designXField;
@property (nonatomic, strong) NSTextField* designYField;
@property (nonatomic, strong) NSTextField* designWField;
@property (nonatomic, strong) NSTextField* designHField;
@property (nonatomic, strong) NSStepper* designXStepper;
@property (nonatomic, strong) NSStepper* designYStepper;
@property (nonatomic, strong) NSStepper* designWStepper;
@property (nonatomic, strong) NSStepper* designHStepper;
@property (nonatomic, strong) NSPopUpButton* designLayerPopup;
@property (nonatomic, copy) NSArray<NSButton*>* designAlignButtons;
@property (nonatomic, copy) NSArray<NSButton*>* designDistributeButtons;
@property (nonatomic, copy) NSString* designLayerSignature;
@property (nonatomic, strong) NSArray* profiles;
@property (nonatomic, copy) NSString* currentPlatform;
@property (nonatomic, copy) NSString* currentDevice;
- (void)send:(NSString*)action;
- (void)toggleCollapse:(id)sender;
- (BOOL)designEditing;
- (void)setDesignJSON:(NSString*)json;
- (void)designToggle:(id)sender;
- (void)designModeChanged:(id)sender;
- (void)designSave:(id)sender;
- (void)designRevert:(id)sender;
- (void)designUndo:(id)sender;
- (void)designRedo:(id)sender;
- (void)designGrid:(id)sender;
- (void)designSnap:(id)sender;
- (void)designGuides:(id)sender;
- (void)designStepChanged:(id)sender;
- (void)designLibrary:(id)sender;
- (void)designReload:(id)sender;
- (void)designAlign:(id)sender;
- (void)designDistribute:(id)sender;
- (void)designFrameField:(id)sender;
- (void)designFrameStepper:(id)sender;
- (void)designLayerChanged:(id)sender;
- (void)designPrune:(id)sender;
- (void)designAutosave:(id)sender;
- (void)designDuplicate:(id)sender;
- (void)resizeDesignPanel;
- (void)applyCollapsed:(BOOL)collapsed;
- (void)applyScreenSize:(NSSize)size;
- (void)applyStripOrientation:(BOOL)top;
- (BOOL)platformPrefersTop;
- (void)applyLayout;
@end

@implementation SofuuStripController

- (instancetype)initWithWindow:(NSWindow*)mainWindow
                    screenView:(SofuuMetalView*)screenView
                  profilesJSON:(const char*)profilesJSON
                      platform:(const char*)platformUTF8
                        device:(const char*)deviceUTF8
                      callback:(SofuuStripCallback)callback
                       userCtx:(void*)userCtx
                    stripOnTop:(BOOL)stripOnTop {
    self = [super init];
    if (!self) return nil;
    _mainWindow = mainWindow;
    _screenView = screenView;
    _screenSize = screenView.bounds.size;
    _callback = callback;
    _userCtx = userCtx;
    _stripOnTop = stripOnTop;
    _collapsed = NO;
    _profiles = @[];
    if (profilesJSON) {
        NSData* data = [NSData dataWithBytes:profilesJSON length:strlen(profilesJSON)];
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if ([root isKindOfClass:[NSDictionary class]] &&
            [root[@"profiles"] isKindOfClass:[NSArray class]]) {
            _profiles = root[@"profiles"];
        }
    }
    if (platformUTF8 && platformUTF8[0]) {
        _currentPlatform = [NSString stringWithUTF8String:platformUTF8];
    }
    if (deviceUTF8 && deviceUTF8[0]) {
        _currentDevice = [NSString stringWithUTF8String:deviceUTF8];
    }
    if (!_currentPlatform && _profiles.count > 0) {
        _currentPlatform = _profiles[0][@"id"] ?: @"ios";
    }
    if (!_currentDevice) {
        NSDictionary* profile = [self currentProfile];
        NSArray* devices = profile[@"devices"];
        if ([devices isKindOfClass:[NSArray class]] && devices.count > 0) {
            _currentDevice = devices[0][@"id"] ?: @"";
        }
    }
    [self buildStrip];
    [self applyLayout];
    return self;
}

- (void)dealloc {
    [[NSNotificationCenter defaultCenter] removeObserver:self];
}

- (void)send:(NSString*)action {
    // The strip now shares the app window, so return first responder to the
    // Metal screen after any control action and keep typing focus on the app.
    if (self.mainWindow && self.screenView) {
        [self.mainWindow makeFirstResponder:self.screenView];
    }
    if (self.callback) self.callback(self.userCtx, action.UTF8String);
}

- (NSButton*)button:(NSString*)title action:(SEL)sel {
    SofuuStripButton* b = [[SofuuStripButton alloc] initWithFrame:NSZeroRect];
    b.title = title;
    b.target = self;
    b.action = sel;
    b.bezelStyle = NSBezelStyleRounded;
    b.controlSize = NSControlSizeSmall;
    b.font = [NSFont systemFontOfSize:11.0 weight:NSFontWeightMedium];
    return b;
}

- (NSStackView*)designRow:(NSArray<NSView*>*)views {
    NSStackView* row = [NSStackView stackViewWithViews:views];
    row.orientation = NSUserInterfaceLayoutOrientationHorizontal;
    row.alignment = NSLayoutAttributeCenterY;
    row.distribution = NSStackViewDistributionFillEqually;
    row.spacing = 4.0;
    return row;
}

- (NSButton*)designMiniButton:(NSString*)title tag:(NSInteger)tag action:(SEL)sel {
    NSButton* button = [self button:title action:sel];
    button.tag = tag;
    button.font = [NSFont systemFontOfSize:10.0 weight:NSFontWeightSemibold];
    button.toolTip = title;
    return button;
}

/// One compact numeric field + stepper. Tags: 0=x, 1=y, 2=width, 3=height.
- (NSStackView*)designFrameCell:(NSString*)label
                           tag:(NSInteger)tag
                         field:(NSTextField**)outField
                       stepper:(NSStepper**)outStepper {
    NSTextField* name = [NSTextField labelWithString:label];
    name.font = [NSFont systemFontOfSize:10.0 weight:NSFontWeightMedium];
    name.textColor = [NSColor secondaryLabelColor];
    [name.widthAnchor constraintEqualToConstant:12.0].active = YES;

    NSTextField* field = [NSTextField textFieldWithString:@""];
    field.tag = tag;
    field.target = self;
    field.action = @selector(designFrameField:);
    field.controlSize = NSControlSizeSmall;
    field.font = [NSFont monospacedDigitSystemFontOfSize:10.0 weight:NSFontWeightRegular];
    field.alignment = NSTextAlignmentRight;
    field.placeholderString = @"0";
    [field.widthAnchor constraintEqualToConstant:44.0].active = YES;

    NSStepper* stepper = [[NSStepper alloc] initWithFrame:NSZeroRect];
    stepper.tag = tag;
    stepper.target = self;
    stepper.action = @selector(designFrameStepper:);
    stepper.controlSize = NSControlSizeSmall;
    stepper.minValue = -10000.0;
    stepper.maxValue = 10000.0;
    stepper.increment = 1.0;
    stepper.valueWraps = NO;
    [stepper.widthAnchor constraintEqualToConstant:14.0].active = YES;

    NSStackView* cell = [NSStackView stackViewWithViews:@[name, field, stepper]];
    cell.orientation = NSUserInterfaceLayoutOrientationHorizontal;
    cell.alignment = NSLayoutAttributeCenterY;
    cell.distribution = NSStackViewDistributionFill;
    cell.spacing = 2.0;
    *outField = field;
    *outStepper = stepper;
    return cell;
}

- (void)buildStrip {
    CGFloat w = kSofuuStripWidth;
    CGFloat h = kSofuuStripHeight;
    SofuuStripView* strip = [[SofuuStripView alloc] initWithFrame:NSMakeRect(0, 0, w, h)];
    strip.wantsLayer = YES;
    strip.layer.backgroundColor = [NSColor windowBackgroundColor].CGColor;
    strip.autoresizingMask = NSViewNotSizable;
    self.stripView = strip;
    [self.mainWindow.contentView addSubview:strip];

    NSView* content = strip;
    content.wantsLayer = YES;

    NSTextField* header = [NSTextField labelWithString:@"EMU"];
    header.font = [NSFont systemFontOfSize:11.0 weight:NSFontWeightBold];
    header.textColor = [NSColor secondaryLabelColor];
    self.collapseButton = [self button:@"»" action:@selector(toggleCollapse:)];
    self.collapseButton.toolTip = @"Collapse strip (⌘.)";
    self.designToggleButton = [self button:@"Design" action:@selector(designToggle:)];
    self.designToggleButton.toolTip = @"Toggle design mode (document sidecar)";
    self.designToggleButton.state = NSControlStateValueOff;
    NSStackView* head = [NSStackView stackViewWithViews:@[
        header, self.designToggleButton, self.collapseButton,
    ]];
    head.orientation = NSUserInterfaceLayoutOrientationHorizontal;
    head.alignment = NSLayoutAttributeCenterY;
    head.distribution = NSStackViewDistributionFill;
    [head setHuggingPriority:NSLayoutPriorityDefaultLow forOrientation:NSLayoutConstraintOrientationHorizontal];

    self.platformPopup = [[SofuuStripPopup alloc] initWithFrame:NSMakeRect(0, 0, w - 24, 24) pullsDown:NO];
    self.platformPopup.controlSize = NSControlSizeSmall;
    self.platformPopup.font = [NSFont systemFontOfSize:11.0];
    [self.platformPopup setTarget:self];
    [self.platformPopup setAction:@selector(platformChanged:)];
    for (NSDictionary* p in self.profiles) {
        NSString* name = p[@"name"] ?: p[@"id"] ?: @"Platform";
        [self.platformPopup addItemWithTitle:name];
        self.platformPopup.lastItem.representedObject = p[@"id"];
    }
    if (self.currentPlatform) {
        for (NSMenuItem* item in self.platformPopup.itemArray) {
            if ([item.representedObject isEqual:self.currentPlatform]) {
                [self.platformPopup selectItem:item];
                break;
            }
        }
    }

    self.devicePopup = [[SofuuStripPopup alloc] initWithFrame:NSMakeRect(0, 0, w - 24, 24) pullsDown:NO];
    self.devicePopup.controlSize = NSControlSizeSmall;
    self.devicePopup.font = [NSFont systemFontOfSize:11.0];
    [self.devicePopup setTarget:self];
    [self.devicePopup setAction:@selector(deviceChanged:)];
    [self reloadDevices];

    NSArray* rows = @[
        [self button:@"Theme" action:@selector(toggleTheme:)],
        [self button:@"Rotate" action:@selector(rotate:)],
        [self button:@"Keyboard" action:@selector(toggleKeyboard:)],
        [self button:@"Bounds" action:@selector(toggleBounds:)],
        [self button:@"Snapshot" action:@selector(snapshot:)],
        [self button:@"Watch" action:@selector(toggleWatch:)],
    ];
    self.pauseButton = [self button:@"Pause" action:@selector(togglePause:)];
    self.pauseButton.toolTip = @"Freeze the engine clock (step-frame)";
    self.stepButton = [self button:@"Step +16.6ms" action:@selector(stepFrame:)];
    self.stepButton.toolTip = @"Advance one 60 Hz frame while paused";
    NSStackView* frameRow = [NSStackView stackViewWithViews:@[
        self.pauseButton, self.stepButton,
    ]];
    frameRow.orientation = NSUserInterfaceLayoutOrientationHorizontal;
    frameRow.distribution = NSStackViewDistributionFillEqually;
    frameRow.spacing = 6.0;

    // ── Design section (D1) ────────────────────────────────────────────────
    // Native controls drive the same design commands as the driver. The
    // section is hidden until the session is enabled; enabling it widens the
    // strip to 208 pt without touching the exact device-sized screen.
    self.designModeControl = [NSSegmentedControl
        segmentedControlWithLabels:@[@"Design", @"Preview"]
                     trackingMode:NSSegmentSwitchTrackingSelectOne
                           target:self
                           action:@selector(designModeChanged:)];
    self.designModeControl.controlSize = NSControlSizeSmall;
    self.designModeControl.font = [NSFont systemFontOfSize:11.0];
    self.designModeControl.selectedSegment = 0;

    self.designSaveButton = [self button:@"Save" action:@selector(designSave:)];
    self.designSaveButton.toolTip = @"Save the design document (⌘S)";
    self.designReloadButton = [self button:@"Reload" action:@selector(designReload:)];
    self.designReloadButton.toolTip = @"Reload the sidecar after an external edit";
    self.designRevertButton = [self button:@"Revert" action:@selector(designRevert:)];
    self.designRevertButton.toolTip = @"Reload the last saved document";
    self.designUndoButton = [self button:@"Undo" action:@selector(designUndo:)];
    self.designUndoButton.toolTip = @"Undo (⌘Z)";
    self.designRedoButton = [self button:@"Redo" action:@selector(designRedo:)];
    self.designRedoButton.toolTip = @"Redo (⇧⌘Z)";
    self.designGridButton = [self button:@"Grid" action:@selector(designGrid:)];
    self.designGridButton.toolTip = @"Toggle the 8 pt grid (G)";
    self.designGridButton.buttonType = NSButtonTypeToggle;
    self.designSnapButton = [self button:@"Snap" action:@selector(designSnap:)];
    self.designSnapButton.toolTip = @"Toggle snapping (⇧G)";
    self.designSnapButton.buttonType = NSButtonTypeToggle;
    self.designGuidesButton = [self button:@"Guides" action:@selector(designGuides:)];
    self.designGuidesButton.toolTip = @"Toggle alignment guides";
    self.designGuidesButton.buttonType = NSButtonTypeToggle;
    self.designStepPopup = [[SofuuStripPopup alloc] initWithFrame:NSZeroRect pullsDown:NO];
    self.designStepPopup.controlSize = NSControlSizeSmall;
    self.designStepPopup.font = [NSFont systemFontOfSize:11.0];
    [self.designStepPopup setTarget:self];
    [self.designStepPopup setAction:@selector(designStepChanged:)];
    for (NSNumber* step in @[@4, @8, @16]) {
        [self.designStepPopup addItemWithTitle:[NSString stringWithFormat:@"%@ pt", step]];
        self.designStepPopup.lastItem.representedObject = step;
    }
    [self.designStepPopup selectItemAtIndex:1];
    self.designLibraryButton = [self button:@"Library" action:@selector(designLibrary:)];
    self.designLibraryButton.toolTip = @"Open the component/effect/icon library (⌘L)";

    // Alignment (tags 0..5) and equal-gap distribution (tags 0..1).
    NSArray<NSString*>* alignTitles = @[@"L", @"C", @"R", @"T", @"M", @"B"];
    NSMutableArray<NSButton*>* alignButtons = [NSMutableArray array];
    for (NSInteger i = 0; i < 6; i++) {
        NSButton* button = [self designMiniButton:alignTitles[i]
                                             tag:i
                                          action:@selector(designAlign:)];
        button.toolTip = @[
            @"Align left", @"Align horizontal centers", @"Align right",
            @"Align top", @"Align vertical centers", @"Align bottom",
        ][i];
        [alignButtons addObject:button];
    }
    self.designAlignButtons = alignButtons;
    self.designDistributeButtons = @[
        [self designMiniButton:@"Dist H" tag:0 action:@selector(designDistribute:)],
        [self designMiniButton:@"Dist V" tag:1 action:@selector(designDistribute:)],
    ];
    self.designDistributeButtons[0].toolTip = @"Equal horizontal gaps (3+ nodes)";
    self.designDistributeButtons[1].toolTip = @"Equal vertical gaps (3+ nodes)";

    NSTextField* xField = nil;
    NSTextField* yField = nil;
    NSTextField* wField = nil;
    NSTextField* hField = nil;
    NSStepper* xStepper = nil;
    NSStepper* yStepper = nil;
    NSStepper* wStepper = nil;
    NSStepper* hStepper = nil;
    NSStackView* xCell = [self designFrameCell:@"X" tag:0 field:&xField stepper:&xStepper];
    NSStackView* yCell = [self designFrameCell:@"Y" tag:1 field:&yField stepper:&yStepper];
    NSStackView* wCell = [self designFrameCell:@"W" tag:2 field:&wField stepper:&wStepper];
    NSStackView* hCell = [self designFrameCell:@"H" tag:3 field:&hField stepper:&hStepper];
    self.designXField = xField;
    self.designYField = yField;
    self.designWField = wField;
    self.designHField = hField;
    self.designXStepper = xStepper;
    self.designYStepper = yStepper;
    self.designWStepper = wStepper;
    self.designHStepper = hStepper;

    self.designLayerPopup = [[SofuuStripPopup alloc] initWithFrame:NSZeroRect pullsDown:NO];
    self.designLayerPopup.controlSize = NSControlSizeSmall;
    self.designLayerPopup.font = [NSFont systemFontOfSize:10.0];
    self.designLayerPopup.toolTip = @"Select a layer";
    [self.designLayerPopup setTarget:self];
    [self.designLayerPopup setAction:@selector(designLayerChanged:)];
    [self.designLayerPopup addItemWithTitle:@"Layers"];

    self.designDuplicateButton = [self designMiniButton:@"Dup" tag:0 action:@selector(designDuplicate:)];
    self.designDuplicateButton.toolTip = @"Duplicate the selected inserted instance";
    self.designPruneButton = [self designMiniButton:@"Prune" tag:0 action:@selector(designPrune:)];
    self.designPruneButton.toolTip = @"Remove overrides for nodes that no longer exist";
    self.designAutosaveButton = [self designMiniButton:@"Autosave" tag:0 action:@selector(designAutosave:)];
    self.designAutosaveButton.buttonType = NSButtonTypeToggle;
    self.designAutosaveButton.toolTip = @"Save after committed edits";

    self.designStatusLabel = [NSTextField labelWithString:@"Unsaved"];
    self.designStatusLabel.font = [NSFont systemFontOfSize:10.0];
    self.designStatusLabel.textColor = [NSColor secondaryLabelColor];
    self.designStatusLabel.lineBreakMode = NSLineBreakByTruncatingTail;
    self.designSelectionLabel = [NSTextField labelWithString:@"No selection"];
    self.designSelectionLabel.font = [NSFont systemFontOfSize:10.0];
    self.designSelectionLabel.textColor = [NSColor secondaryLabelColor];
    self.designSelectionLabel.lineBreakMode = NSLineBreakByTruncatingMiddle;

    self.designBox = [NSStackView stackViewWithViews:@[
        self.designModeControl,
        [self designRow:@[self.designSaveButton, self.designReloadButton, self.designRevertButton]],
        [self designRow:@[self.designUndoButton, self.designRedoButton]],
        [self designRow:@[self.designGridButton, self.designSnapButton, self.designGuidesButton]],
        [self designRow:@[self.designStepPopup, self.designLibraryButton]],
        [self designRow:@[self.designAlignButtons[0], self.designAlignButtons[1], self.designAlignButtons[2]]],
        [self designRow:@[self.designAlignButtons[3], self.designAlignButtons[4], self.designAlignButtons[5]]],
        [self designRow:@[self.designDistributeButtons[0], self.designDistributeButtons[1]]],
        [self designRow:@[xCell, yCell]],
        [self designRow:@[wCell, hCell]],
        self.designLayerPopup,
        [self designRow:@[self.designDuplicateButton, self.designPruneButton, self.designAutosaveButton]],
        self.designStatusLabel,
        self.designSelectionLabel,
    ]];
    self.designBox.orientation = NSUserInterfaceLayoutOrientationVertical;
    self.designBox.alignment = NSLayoutAttributeLeading;
    self.designBox.distribution = NSStackViewDistributionFill;
    self.designBox.spacing = 4.0;
    self.designBox.hidden = YES;

    // D5: the GPU panel replaces the native design section. The controls above
    // stay allocated but are never shown; the panel is the only design UI.
    self.panelView = [[SofuuPanelView alloc] initWithFrame:NSZeroRect];
    self.panelView.wantsLayer = YES;
    self.panelView.hidden = YES;
    self.panelView.translatesAutoresizingMaskIntoConstraints = NO;
    CAMetalLayer* panelLayer = (CAMetalLayer*)self.panelView.layer;
    panelLayer.opaque = NO;
    panelLayer.masksToBounds = YES;
    panelLayer.cornerRadius = 8.0;
    self.panelHeight = [self.panelView.heightAnchor constraintEqualToConstant:520.0];
    self.panelHeight.active = YES;

    self.stack = [NSStackView stackViewWithViews:@[
        head, self.platformPopup, self.devicePopup,
        rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], frameRow,
        self.panelView,
    ]];
    self.stack.translatesAutoresizingMaskIntoConstraints = NO;
    [content addSubview:self.stack];

    NSMutableArray<NSLayoutConstraint*>* vertical = [NSMutableArray array];
    [vertical addObject:[self.stack.leadingAnchor constraintEqualToAnchor:content.leadingAnchor]];
    [vertical addObject:[self.stack.trailingAnchor constraintEqualToAnchor:content.trailingAnchor]];
    [vertical addObject:[self.stack.topAnchor constraintEqualToAnchor:content.topAnchor]];
    for (NSView* v in self.stack.arrangedSubviews) {
        [vertical addObject:[v.widthAnchor constraintEqualToConstant:w - 16]];
    }
    self.verticalConstraints = vertical;

    self.platformPopup.translatesAutoresizingMaskIntoConstraints = NO;
    self.devicePopup.translatesAutoresizingMaskIntoConstraints = NO;
    self.horizontalConstraints = @[
        [self.stack.leadingAnchor constraintEqualToAnchor:content.leadingAnchor],
        [self.stack.centerYAnchor constraintEqualToAnchor:content.centerYAnchor],
        [self.platformPopup.widthAnchor constraintEqualToConstant:110.0],
        [self.devicePopup.widthAnchor constraintEqualToConstant:150.0],
    ];

    [self applyStripOrientation:self.stripOnTop];

    // Collapsed tab: the same single window shrinks to screen + 28 pt tab.
    self.collapsedButton = [self button:@"«" action:@selector(toggleCollapse:)];
    self.collapsedButton.toolTip = @"Expand strip (⌘.)";
    self.collapsedButton.hidden = YES;
    self.collapsedButton.translatesAutoresizingMaskIntoConstraints = NO;
    [content addSubview:self.collapsedButton];
    [NSLayoutConstraint activateConstraints:@[
        [self.collapsedButton.leadingAnchor constraintEqualToAnchor:content.leadingAnchor],
        [self.collapsedButton.topAnchor constraintEqualToAnchor:content.topAnchor],
        [self.collapsedButton.widthAnchor constraintEqualToConstant:kSofuuStripCollapsed],
        [self.collapsedButton.heightAnchor constraintEqualToConstant:kSofuuStripCollapsed],
    ]];
}

- (void)reloadDevices {
    [self.devicePopup removeAllItems];
    NSDictionary* profile = [self currentProfile];
    NSArray* devices = profile[@"devices"];
    if (![devices isKindOfClass:[NSArray class]]) return;
    for (NSDictionary* d in devices) {
        NSString* name = d[@"name"] ?: d[@"id"] ?: @"Device";
        [self.devicePopup addItemWithTitle:name];
        self.devicePopup.lastItem.representedObject = d[@"id"];
    }
    if (self.currentDevice) {
        for (NSMenuItem* item in self.devicePopup.itemArray) {
            if ([item.representedObject isEqual:self.currentDevice]) {
                [self.devicePopup selectItem:item];
                break;
            }
        }
    }
}

- (NSDictionary*)currentProfile {
    for (NSDictionary* p in self.profiles) {
        if ([p[@"id"] isEqual:self.currentPlatform]) return p;
    }
    return self.profiles.count ? self.profiles[0] : nil;
}

- (NSDictionary*)currentDeviceDict {
    NSDictionary* profile = [self currentProfile];
    NSArray* devices = profile[@"devices"];
    if (![devices isKindOfClass:[NSArray class]]) return nil;
    for (NSDictionary* d in devices) {
        if ([d[@"id"] isEqual:self.currentDevice]) return d;
    }
    return devices.count ? devices[0] : nil;
}

- (void)platformChanged:(NSPopUpButton*)sender {
    NSString* pid = sender.selectedItem.representedObject;
    if (!pid) return;
    self.currentPlatform = pid;
    self.currentDevice = nil;
    [self reloadDevices];
    [self resizeForCurrentDevice];
    [self send:[NSString stringWithFormat:@"platform:%@", pid]];
}

- (void)deviceChanged:(NSPopUpButton*)sender {
    NSString* did = sender.selectedItem.representedObject;
    if (!did) return;
    self.currentDevice = did;
    [self resizeForCurrentDevice];
    [self send:[NSString stringWithFormat:@"device:%@", did]];
}

- (void)resizeForCurrentDevice {
    NSDictionary* d = [self currentDeviceDict];
    if (!d) return;
    CGFloat w = [d[@"width"] doubleValue];
    CGFloat h = [d[@"height"] doubleValue];
    if (self.landscape) {
        CGFloat t = w;
        w = h;
        h = t;
    }
    if (w > 100.0 && h > 100.0) {
        [self applyScreenSize:NSMakeSize(w, h)];
    }
}

- (void)toggleTheme:(id)sender { [self send:@"theme:toggle"]; }
- (void)rotate:(id)sender {
    self.landscape = !self.landscape;
    [self resizeForCurrentDevice];
    [self send:@"rotate"];
}
- (void)toggleKeyboard:(id)sender { [self send:@"keyboard:toggle"]; }
- (void)toggleBounds:(id)sender { [self send:@"bounds:toggle"]; }
- (void)snapshot:(id)sender { [self send:@"snapshot"]; }
- (void)toggleWatch:(id)sender { [self send:@"watch:toggle"]; }
- (void)togglePause:(id)sender {
    self.paused = !self.paused;
    self.pauseButton.title = self.paused ? @"Resume" : @"Pause";
    [self send:self.paused ? @"pause" : @"resume"];
}
- (void)stepFrame:(id)sender {
    if (!self.paused) {
        self.paused = YES;
        self.pauseButton.title = @"Resume";
        [self send:@"pause"];
    }
    [self send:@"step"];
}

- (BOOL)designEditing {
    return self.designEnabled && !self.designPreview;
}

- (void)designToggle:(id)sender {
    [self send:@"design:toggle"];
}

- (void)designModeChanged:(id)sender {
    [self send:self.designModeControl.selectedSegment == 0
                     ? @"design:mode:design"
                     : @"design:mode:preview"];
}

- (void)designSave:(id)sender { [self send:@"design:save"]; }
- (void)designRevert:(id)sender { [self send:@"design:revert"]; }
- (void)designUndo:(id)sender { [self send:@"design:undo"]; }
- (void)designRedo:(id)sender { [self send:@"design:redo"]; }
- (void)designGrid:(id)sender { [self send:@"design:grid"]; }
- (void)designSnap:(id)sender { [self send:@"design:snap"]; }
- (void)designGuides:(id)sender { [self send:@"design:guides"]; }
- (void)designLibrary:(id)sender { [self send:@"design:library"]; }

- (void)designStepChanged:(id)sender {
    NSNumber* step = self.designStepPopup.selectedItem.representedObject;
    if (![step isKindOfClass:[NSNumber class]]) return;
    [self send:[NSString stringWithFormat:@"design:step:%@", step]];
}

- (void)designAlign:(id)sender {
    NSArray<NSString*>* edges = @[@"left", @"center", @"right", @"top", @"middle", @"bottom"];
    NSInteger tag = [(NSButton*)sender tag];
    if (tag < 0 || tag >= (NSInteger)edges.count) return;
    [self send:[@"design:align:" stringByAppendingString:edges[tag]]];
}

- (void)designDistribute:(id)sender {
    NSInteger tag = [(NSButton*)sender tag];
    [self send:tag == 0 ? @"design:distribute:h" : @"design:distribute:v"];
}

- (void)designFrameField:(id)sender {
    NSTextField* field = (NSTextField*)sender;
    NSInteger tag = field.tag;
    NSString* axis = @[@"x", @"y", @"w", @"h"][(NSUInteger)tag];
    [self send:[NSString stringWithFormat:@"design:frame:%@:%g", axis, field.doubleValue]];
}

- (void)designFrameStepper:(id)sender {
    NSStepper* stepper = (NSStepper*)sender;
    NSInteger tag = stepper.tag;
    NSString* axis = @[@"x", @"y", @"w", @"h"][(NSUInteger)tag];
    NSTextField* field = @[self.designXField, self.designYField,
                           self.designWField, self.designHField][(NSUInteger)tag];
    field.doubleValue = stepper.doubleValue;
    [self send:[NSString stringWithFormat:@"design:frame:%@:%g", axis, stepper.doubleValue]];
}

- (void)designLayerChanged:(id)sender {
    NSString* key = self.designLayerPopup.selectedItem.representedObject;
    if ([key isKindOfClass:[NSString class]] && key.length > 0) {
        [self send:[@"design:layer:" stringByAppendingString:key]];
    }
}

- (void)designReload:(id)sender { [self send:@"design:reload"]; }
- (void)designPrune:(id)sender { [self send:@"design:prune"]; }
- (void)designAutosave:(id)sender { [self send:@"design:autosave"]; }
- (void)designDuplicate:(id)sender { [self send:@"design:duplicate"]; }

/// Compact design state from `state_json.design`. Updating native chrome
/// happens here, never by polling JS, and no control enters the app frame.
/// Fit the panel into the space below the fixed emulator controls. Design
/// mode always uses the side strip, so the panel grows with the screen height.
- (void)resizeDesignPanel {
    if (!self.panelView || !self.stripView) return;
    CGFloat available = self.stripView.bounds.size.height - 290.0;
    CGFloat height = MAX(200.0, MIN(760.0, available));
    if (fabs(self.panelHeight.constant - height) > 0.5) {
        self.panelHeight.constant = height;
    }
}

- (void)setDesignJSON:(NSString*)json {
    if (![json isKindOfClass:[NSString class]] || json.length == 0) return;    NSData* data = [json dataUsingEncoding:NSUTF8StringEncoding];
    id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![root isKindOfClass:[NSDictionary class]]) return;

    BOOL enabled = [root[@"enabled"] boolValue];
    BOOL preview = [root[@"preview"] boolValue];
    BOOL writable = root[@"writable"] ? [root[@"writable"] boolValue] : YES;
    BOOL wasEnabled = self.designEnabled;
    self.designEnabled = enabled;
    self.designPreview = preview;
    self.designToggleButton.state = enabled ? NSControlStateValueOn : NSControlStateValueOff;
    self.designToggleButton.title = enabled ? @"Design ✓" : @"Design";
    [self.designBox setHidden:YES];
    // D5: the GPU panel is the design surface. It replaces the native section
    // whenever the session is enabled and the strip is expanded.
    BOOL showPanel = enabled && !self.collapsed;
    if (self.panelView.hidden == showPanel) {
        [self.panelView setHidden:!showPanel];
        if (showPanel) [self resizeDesignPanel];
    }
    if (wasEnabled != enabled) {
        [self applyLayout];
    }
    self.designModeControl.selectedSegment = preview ? 1 : 0;

    BOOL dirty = [root[@"dirty"] boolValue];
    id rawError = root[@"last_error"];
    NSString* error = [rawError isKindOfClass:[NSString class]] ? rawError : nil;
    NSString* savedAt = [root[@"saved_at"] isKindOfClass:[NSString class]]
        ? root[@"saved_at"] : nil;
    if (error.length > 0) {
        self.designStatusLabel.stringValue = error;
        self.designStatusLabel.textColor = [NSColor systemRedColor];
    } else if (!writable) {
        self.designStatusLabel.stringValue = @"Read-only (newer document)";
        self.designStatusLabel.textColor = [NSColor systemOrangeColor];
    } else if (dirty) {
        self.designStatusLabel.stringValue = @"Unsaved";
        self.designStatusLabel.textColor = [NSColor systemOrangeColor];
    } else if (savedAt.length > 0) {
        self.designStatusLabel.stringValue =
            [NSString stringWithFormat:@"Saved %@", savedAt];
        self.designStatusLabel.textColor = [NSColor secondaryLabelColor];
    } else {
        self.designStatusLabel.stringValue = @"Saved";
        self.designStatusLabel.textColor = [NSColor secondaryLabelColor];
    }

    [self.designSaveButton setEnabled:dirty && writable];
    [self.designReloadButton setEnabled:writable];
    BOOL conflict = [root[@"external_conflict"] boolValue];
    [self.designRevertButton setEnabled:dirty || conflict];
    NSInteger undo = [root[@"undo_depth"] integerValue];
    NSInteger redo = [root[@"redo_depth"] integerValue];
    [self.designUndoButton setEnabled:undo > 0];
    [self.designRedoButton setEnabled:redo > 0];

    NSDictionary* grid = [root[@"grid"] isKindOfClass:[NSDictionary class]]
        ? root[@"grid"] : @{};
    self.designGridButton.state = [grid[@"visible"] boolValue]
        ? NSControlStateValueOn : NSControlStateValueOff;
    self.designSnapButton.state = [grid[@"snap"] boolValue]
        ? NSControlStateValueOn : NSControlStateValueOff;
    self.designGuidesButton.state = [grid[@"guides"] boolValue]
        ? NSControlStateValueOn : NSControlStateValueOff;
    NSNumber* step = [grid[@"step"] isKindOfClass:[NSNumber class]] ? grid[@"step"] : nil;
    if (step) {
        for (NSMenuItem* item in self.designStepPopup.itemArray) {
            if ([item.representedObject isEqualToNumber:step]) {
                [self.designStepPopup selectItem:item];
                break;
            }
        }
    }

    NSArray* selected = [root[@"selected"] isKindOfClass:[NSArray class]]
        ? root[@"selected"] : @[];
    if (selected.count == 0) {
        self.designSelectionLabel.stringValue = @"No selection";
    } else {
        NSString* key = selected.lastObject;
        if (key.length > 28) {
            key = [@"…" stringByAppendingString:
                [key substringFromIndex:key.length - 27]];
        }
        self.designSelectionLabel.stringValue =
            [NSString stringWithFormat:@"%lu selected · %@",
                (unsigned long)selected.count, key];
    }

    NSDictionary* library = [root[@"library"] isKindOfClass:[NSDictionary class]]
        ? root[@"library"] : @{};
    BOOL running = [library[@"running"] boolValue];
    self.designLibraryButton.title = running ? @"Library ●" : @"Library";

    // Numeric inspector (D3.4): primary frame in device points.
    NSArray* frame = [root[@"frame"] isKindOfClass:[NSArray class]] ? root[@"frame"] : nil;
    BOOL hasFrame = frame.count == 4 && [frame[0] isKindOfClass:[NSNumber class]];
    NSArray<NSTextField*>* fields = @[
        self.designXField, self.designYField, self.designWField, self.designHField,
    ];
    NSArray<NSStepper*>* steppers = @[
        self.designXStepper, self.designYStepper, self.designWStepper, self.designHStepper,
    ];
    id firstResponder = self.mainWindow.firstResponder;
    for (NSInteger i = 0; i < 4; i++) {
        NSTextField* field = fields[(NSUInteger)i];
        NSStepper* stepper = steppers[(NSUInteger)i];
        field.enabled = hasFrame && writable;
        stepper.enabled = hasFrame && writable;
        if (!hasFrame) {
            if (firstResponder != field) field.stringValue = @"";
            stepper.doubleValue = 0.0;
            continue;
        }
        double value = [frame[(NSUInteger)i] doubleValue];
        stepper.doubleValue = value;
        if (firstResponder != field) {
            BOOL integral = fabs(value - round(value)) < 0.05;
            field.stringValue = integral
                ? [NSString stringWithFormat:@"%.0f", value]
                : [NSString stringWithFormat:@"%.1f", value];
        }
    }

    // Layer list: paint order reversed, depth-indented, primary preselected.
    NSArray* layers = [root[@"layers"] isKindOfClass:[NSArray class]] ? root[@"layers"] : @[];
    NSMutableString* signature = [NSMutableString string];
    for (NSDictionary* layer in layers) {
        if (![layer isKindOfClass:[NSDictionary class]]) continue;
        [signature appendFormat:@"%@|", layer[@"key"] ?: @""];
    }
    if (![signature isEqualToString:self.designLayerSignature ?: @""]) {
        self.designLayerSignature = signature;
        [self.designLayerPopup removeAllItems];
        if (layers.count == 0) {
            [self.designLayerPopup addItemWithTitle:@"No layers"];
        } else {
            for (NSDictionary* layer in layers) {
                if (![layer isKindOfClass:[NSDictionary class]]) continue;
                NSString* key = layer[@"key"] ?: @"";
                NSString* name = layer[@"id"];
                if (![name isKindOfClass:[NSString class]] || name.length == 0) name = key;
                NSInteger depth = [layer[@"depth"] integerValue];
                NSMutableString* title = [NSMutableString string];
                for (NSInteger i = 0; i < MIN(depth, 8); i++) [title appendString:@"  "];
                [title appendString:name];
                if ([layer[@"instance"] boolValue]) [title appendString:@" ·inst"];
                [self.designLayerPopup addItemWithTitle:title];
                self.designLayerPopup.lastItem.representedObject = key;
            }
        }
    }
    NSString* primary = [root[@"primary"] isKindOfClass:[NSString class]]
        ? root[@"primary"] : nil;
    self.designLayerPopup.enabled = layers.count > 0;
    if (primary.length > 0) {
        for (NSMenuItem* item in self.designLayerPopup.itemArray) {
            if ([item.representedObject isEqual:primary]) {
                [self.designLayerPopup selectItem:item];
                break;
            }
        }
    }

    NSUInteger selectionCount = selected.count;
    for (NSButton* button in self.designAlignButtons) {
        button.enabled = writable && selectionCount >= 2;
    }
    for (NSButton* button in self.designDistributeButtons) {
        button.enabled = writable && selectionCount >= 3;
    }
    BOOL canDuplicate = [root[@"can_duplicate"] boolValue];
    self.designDuplicateButton.enabled = writable && canDuplicate;
    self.designDuplicateButton.toolTip = canDuplicate
        ? @"Duplicate the selected inserted instance"
        : @"Only inserted instances can be duplicated; app-owned nodes keep their source tree";
    NSInteger prunable = [root[@"prunable"] integerValue];
    self.designPruneButton.title = prunable > 0
        ? [NSString stringWithFormat:@"Prune %ld", (long)prunable]
        : @"Prune";
    self.designPruneButton.enabled = writable && prunable > 0;
    self.designAutosaveButton.state = [root[@"autosave"] boolValue]
        ? NSControlStateValueOn : NSControlStateValueOff;
    self.designAutosaveButton.enabled = writable;

    if ([root[@"external_conflict"] boolValue] && error.length == 0) {
        self.designStatusLabel.stringValue = @"Disk changed — Reload";
        self.designStatusLabel.textColor = [NSColor systemOrangeColor];
    }

    if (wasEnabled != enabled) {
        [self applyLayout];
    }
}

- (void)toggleCollapse:(id)sender {
    [self applyCollapsed:!self.collapsed];
}

- (void)applyCollapsed:(BOOL)collapsed {
    if (self.collapsed == collapsed) {
        [self applyLayout];
        return;
    }
    self.collapsed = collapsed;
    [self.stack setHidden:collapsed];
    [self.collapsedButton setHidden:!collapsed];
    if (self.panelView) {
        [self.panelView setHidden:collapsed || !self.designEnabled];
    }
    NSLog(@"[sofuu-gpu] strip %@", collapsed ? @"collapsed" : @"expanded");
    [self applyLayout];
    [self send:collapsed ? @"collapse" : @"expand"];
}

- (void)applyScreenSize:(NSSize)size {
    if (size.width < 1.0 || size.height < 1.0) return;
    self.screenSize = size;
    [self applyLayout];
}

- (BOOL)platformPrefersTop {
    return [self.currentPlatform isEqualToString:@"macos"] ||
           [self.currentPlatform isEqualToString:@"windows"] ||
           [self.currentPlatform isEqualToString:@"linux"];
}

- (void)applyStripOrientation:(BOOL)top {
    [NSLayoutConstraint deactivateConstraints:self.verticalConstraints];
    [NSLayoutConstraint deactivateConstraints:self.horizontalConstraints];
    self.stripOnTop = top;
    if (top) {
        // Desktop: one compact horizontal bar spanning the screen width.
        self.stack.orientation = NSUserInterfaceLayoutOrientationHorizontal;
        self.stack.alignment = NSLayoutAttributeCenterY;
        self.stack.distribution = NSStackViewDistributionFill;
        self.stack.spacing = 6.0;
        self.stack.edgeInsets = NSEdgeInsetsMake(6, 8, 6, 8);
        [NSLayoutConstraint activateConstraints:self.horizontalConstraints];
    } else {
        self.stack.orientation = NSUserInterfaceLayoutOrientationVertical;
        self.stack.alignment = NSLayoutAttributeLeading;
        self.stack.distribution = NSStackViewDistributionFill;
        self.stack.spacing = 6.0;
        self.stack.edgeInsets = NSEdgeInsetsMake(8, 8, 8, 8);
        [NSLayoutConstraint activateConstraints:self.verticalConstraints];
    }
}

// One window: the screen subview stays exactly `screenSize`; the strip is a
// sibling inside the same content view and the window grows around both.
- (void)applyLayout {
    NSWindow* window = self.mainWindow;
    if (!window || !self.screenView || !self.stripView) return;
    NSSize screen = self.screenSize;

    // Touch profiles keep the strip beside the screen. Wide desktop profiles
    // use a full-width bar above it; narrow desktop widths stay beside so the
    // controls never clip. The orientation follows platform/device switches.
    BOOL wantsTop = !self.designEnabled &&
                    [self platformPrefersTop] &&
                    screen.width >= kSofuuStripTopMinWidth;
    if (wantsTop) {
        NSScreen* hostScreen = window.screen ?: [NSScreen mainScreen];
        CGFloat neededH = screen.height + kSofuuStripGap + kSofuuStripTopHeight;
        if (hostScreen && neededH > hostScreen.visibleFrame.size.height) {
            wantsTop = NO;
        }
    }
    if (wantsTop != self.stripOnTop) {
        [self applyStripOrientation:wantsTop];
    }

    CGFloat stripW;
    CGFloat stripH;
    CGFloat contentW;
    CGFloat contentH;
    NSRect screenFrame;
    NSRect stripFrame;

    if (self.stripOnTop) {
        screenFrame = NSMakeRect(0, 0, screen.width, screen.height);
        if (self.collapsed) {
            stripW = kSofuuStripCollapsed;
            stripH = kSofuuStripCollapsed;
            contentW = screen.width;
            contentH = screen.height + kSofuuStripGap + stripH;
            stripFrame = NSMakeRect(screen.width - stripW,
                                    screen.height + kSofuuStripGap, stripW, stripH);
        } else {
            // A compact full-width bar above the screen; it can never leave a
            // transparent column the way a fixed 176 pt panel would.
            stripW = screen.width;
            stripH = kSofuuStripTopHeight;
            contentW = screen.width;
            contentH = screen.height + kSofuuStripGap + stripH;
            stripFrame = NSMakeRect(0, screen.height + kSofuuStripGap, stripW, stripH);
        }
    } else {
        stripW = self.collapsed
            ? kSofuuStripCollapsed
            : (self.designEnabled ? kSofuuDesignStripWidth : kSofuuStripWidth);
        stripH = self.collapsed ? kSofuuStripCollapsed : MAX(screen.height, kSofuuStripHeight);
        contentW = screen.width + kSofuuStripGap + stripW;
        contentH = MAX(screen.height, stripH);
        screenFrame = NSMakeRect(0, contentH - screen.height, screen.width, screen.height);
        stripFrame = NSMakeRect(screen.width + kSofuuStripGap,
                                contentH - stripH, stripW, stripH);
    }

    // Resize the window first, then pin both subviews: the Metal screen never
    // absorbs the strip region, so app metrics/captures stay device-exact.
    [window setContentSize:NSMakeSize(contentW, contentH)];
    self.screenView.frame = screenFrame;
    self.stripView.frame = stripFrame;
    [self resizeDesignPanel];

    // Keep the whole single window on the host display after platform/device
    // switches and strip collapse, including when it was parked at an edge.
    // A device can be taller than the work area (411x914 next to a 176 pt
    // strip on a 1512x884 desktop). In that case top-align and let the bottom
    // run past the dock: moving it down to the work-area floor would hide the
    // app under the menu bar, which is the regression R3 asserts against.
    NSScreen* hostScreen = window.screen ?: [NSScreen mainScreen];
    if (hostScreen) {
        NSRect visible = hostScreen.visibleFrame;
        NSRect wf = window.frame;
        if (NSMaxX(wf) > NSMaxX(visible)) wf.origin.x = NSMaxX(visible) - wf.size.width;
        if (NSMaxY(wf) > NSMaxY(visible)) wf.origin.y = NSMaxY(visible) - wf.size.height;
        if (wf.origin.x < NSMinX(visible)) wf.origin.x = NSMinX(visible);
        if (wf.size.height <= visible.size.height && wf.origin.y < NSMinY(visible)) {
            wf.origin.y = NSMinY(visible);
        }
        [window setFrameOrigin:wf.origin];
    }
}

@end

#endif /* TARGET_OS_OSX */

typedef struct {
    uint32_t kind;
    uint32_t start;
    uint32_t count;
    uint32_t _pad;
} SofuuDrawCmd;

// Mirrors `sofuu_ui::BackdropRegion` (64 B). Only the blur radius is read here; the
// attributes are consumed by the backdrop pipeline.
typedef struct {
    float rect[4];
    float radii[4];
    uint32_t tint;
    uint32_t rim;
    float params[4];
    uint32_t clip_id;
    uint32_t _pad;
} SofuuBackdropRegion;

/* One entry of the static-backdrop LRU. The snapshot dimensions are baked in,
 * so a surface resize drops every slot (see ensure_blur_textures). */
@interface SofuuBlurSlot : NSObject
@property (nonatomic, strong) id<MTLTexture> snapshotTexture;
@property (nonatomic, strong) id<MTLTexture> blurTextureA;
@property (nonatomic, strong) id<MTLTexture> blurTextureB;
@property (nonatomic, assign) BOOL valid;
@property (nonatomic, assign) uint64_t key;
@property (nonatomic, assign) uint64_t lastUsed;
@end

@implementation SofuuBlurSlot
@end

@interface SofuuMacWindow : NSObject {
    NSUInteger uploadQuiet[9];
}
#if TARGET_OS_OSX
@property (nonatomic, strong) NSWindow* window;
@property (nonatomic, strong) SofuuMetalView* view;
@property (nonatomic, strong) SofuuWindowDelegate* delegate;
#endif
@property (nonatomic, strong) CAMetalLayer* metalLayer;
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLRenderPipelineState> quadPipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> ribbonPipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> strokePipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> glyphPipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> spritePipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> effectPipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> particlePipeline;
@property (nonatomic, strong) id<MTLRenderPipelineState> backdropPipeline;
@property (nonatomic, assign) BOOL effectsBypassed;
@property (nonatomic, strong) id<MTLComputePipelineState> blurDownPipeline;
@property (nonatomic, strong) id<MTLComputePipelineState> blurKawasePipeline;
@property (nonatomic, strong) id<MTLTexture> atlasTexture;
@property (nonatomic, strong) id<MTLTexture> iconTexture;
@property (nonatomic, strong) id<MTLTexture> emojiTexture;
@property (nonatomic, strong) id<MTLTexture> imageTexture;
@property (nonatomic, assign) uint32_t imagePageCount;
@property (nonatomic, strong) id<MTLSamplerState> atlasSampler;
@property (nonatomic, strong) NSMutableArray<SofuuBlurSlot*>* blurSlots;
@property (nonatomic, assign) NSUInteger blurWidth;
@property (nonatomic, assign) NSUInteger blurHeight;
@property (nonatomic, assign) uint64_t atlasRevision;
@property (nonatomic, assign) uint64_t blurClock;
@property (nonatomic, assign) uint64_t blurCacheHits;
@property (nonatomic, assign) uint64_t blurCacheMisses;
@property (nonatomic, strong) id<MTLBuffer> clipBuf;
@property (nonatomic, strong) id<MTLBuffer> quadBuf;
@property (nonatomic, strong) id<MTLBuffer> ribbonBuf;
@property (nonatomic, strong) id<MTLBuffer> strokeBuf;
@property (nonatomic, strong) id<MTLBuffer> glyphBuf;
@property (nonatomic, strong) id<MTLBuffer> iconBuf;
@property (nonatomic, strong) id<MTLBuffer> effectBuf;
@property (nonatomic, strong) id<MTLBuffer> particleBuf;
@property (nonatomic, strong) id<MTLBuffer> backdropBuf;
/* Triple-buffered upload rings: a frame memcpys into one of three equal
 * slots and binds the matching offset, so the CPU never overwrites bytes the
 * GPU is still reading from the previous frame. `uploadCommands` holds the
 * command buffer that owns each slot; reuse waits for it first. */
@property (nonatomic, assign) NSUInteger uploadSlot;
@property (nonatomic, strong) NSMutableArray* uploadCommands;
- (NSUInteger*)uploadQuietSlot:(NSUInteger)index;
@end

@implementation SofuuMacWindow
- (NSUInteger*)uploadQuietSlot:(NSUInteger)index {
    return &uploadQuiet[index % 9];
}
@end

static id<MTLRenderPipelineState> make_pipeline(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    NSString* vertName,
    NSString* fragName,
    NSError** errOut
) {
    id<MTLFunction> vf = [lib newFunctionWithName:vertName];
    id<MTLFunction> ff = [lib newFunctionWithName:fragName];
    if (!vf || !ff) return nil;

    MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vf;
    desc.fragmentFunction = ff;
    MTLRenderPipelineColorAttachmentDescriptor* att = desc.colorAttachments[0];
    att.pixelFormat = MTLPixelFormatBGRA8Unorm;
    att.blendingEnabled = YES;
    att.rgbBlendOperation = MTLBlendOperationAdd;
    att.alphaBlendOperation = MTLBlendOperationAdd;
    att.sourceRGBBlendFactor = MTLBlendFactorOne;
    att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    att.sourceAlphaBlendFactor = MTLBlendFactorOne;
    att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;

    return [device newRenderPipelineStateWithDescriptor:desc error:errOut];
}

static id<MTLComputePipelineState> make_compute_pipeline(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    NSString* name,
    NSError** errOut
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    return [device newComputePipelineStateWithFunction:fn error:errOut];
}

static id<MTLTexture> make_texture(
    id<MTLDevice> device,
    NSUInteger width,
    NSUInteger height,
    MTLTextureUsage usage
) {
    MTLTextureDescriptor* desc = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                     width:MAX(1, width)
                                    height:MAX(1, height)
                                 mipmapped:NO];
    desc.usage = usage;
    desc.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:desc];
}

static const NSUInteger kSofuuMaxCachedBackdrops = 4;

static void invalidate_blur_cache(SofuuMacWindow* win) {
    for (SofuuBlurSlot* slot in win.blurSlots) slot.valid = NO;
}

/* Drop every slot when the drawable size changes: snapshot/blur textures are
 * allocated at the surface size and cannot be resized in place. */
static void ensure_blur_textures(SofuuMacWindow* win, NSUInteger width, NSUInteger height) {
    if (win.blurSlots.count > 0 && win.blurWidth == width && win.blurHeight == height) return;
    win.blurWidth = width;
    win.blurHeight = height;
    win.blurSlots = [NSMutableArray arrayWithCapacity:kSofuuMaxCachedBackdrops];
}

/* LRU lookup: return the slot that already holds `key`, else the least
 * recently used slot (or a newly allocated one until all 4 exist). A miss
 * leaves `valid = NO` so the caller re-runs the blur chain. */
static SofuuBlurSlot* blur_slot_for_key(
    SofuuMacWindow* win,
    NSUInteger width,
    NSUInteger height,
    uint64_t key
) {
    ensure_blur_textures(win, width, height);
    win.blurClock += 1;
    uint64_t now = win.blurClock;
    for (SofuuBlurSlot* slot in win.blurSlots) {
        if (slot.valid && slot.key == key) {
            slot.lastUsed = now;
            win.blurCacheHits += 1;
            return slot;
        }
    }
    win.blurCacheMisses += 1;
    SofuuBlurSlot* slot = nil;
    if (win.blurSlots.count < kSofuuMaxCachedBackdrops) {
        slot = [[SofuuBlurSlot alloc] init];
        slot.snapshotTexture = make_texture(win.device, width, height,
                                            MTLTextureUsageShaderRead);
        slot.blurTextureA = make_texture(win.device, width / 2, height / 2,
                                         MTLTextureUsageShaderRead |
                                             MTLTextureUsageShaderWrite);
        slot.blurTextureB = make_texture(win.device, width / 2, height / 2,
                                         MTLTextureUsageShaderRead |
                                             MTLTextureUsageShaderWrite);
        [win.blurSlots addObject:slot];
    } else {
        slot = win.blurSlots[0];
        for (SofuuBlurSlot* candidate in win.blurSlots) {
            if (candidate.lastUsed < slot.lastUsed) slot = candidate;
        }
    }
    slot.lastUsed = now;
    slot.valid = NO;
    return slot;
}

static inline uint64_t fnv1a_bytes(uint64_t h, const void* ptr, size_t len) {
    if (!ptr || len == 0) return h;
    const uint8_t* p = (const uint8_t*)ptr;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t compute_backdrop_cache_key(
    SofuuMacWindow* win,
    uint32_t target_w,
    uint32_t target_h,
    float blur_scale,
    uint32_t cmd_idx,
    const SofuuFrameUniforms* uniforms,
    const void* clips,
    uint32_t clips_count,
    const void* quads,
    uint32_t quads_count,
    const void* ribbons,
    uint32_t ribbons_count,
    const void* strokes,
    uint32_t strokes_count,
    const void* glyphs,
    uint32_t glyphs_count,
    const void* icons,
    uint32_t icons_count,
    const void* effects,
    uint32_t effects_count,
    const void* particles,
    uint32_t particles_count,
    const void* backdrops,
    uint32_t backdrops_count,
    const SofuuDrawCmd* cmds
) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, &target_w, sizeof(target_w));
    h = fnv1a_bytes(h, &target_h, sizeof(target_h));
    uint64_t rev = win.atlasRevision;
    h = fnv1a_bytes(h, &rev, sizeof(rev));
    h = fnv1a_bytes(h, &blur_scale, sizeof(blur_scale));
    if (uniforms) {
        h = fnv1a_bytes(h, uniforms->viewport_size, sizeof(uniforms->viewport_size));
        h = fnv1a_bytes(h, uniforms->atlas_size, sizeof(uniforms->atlas_size));
        h = fnv1a_bytes(h, &uniforms->scale_factor, sizeof(uniforms->scale_factor));
    }
    h = fnv1a_bytes(h, &clips_count, sizeof(clips_count));
    if (clips && clips_count > 0) {
        h = fnv1a_bytes(h, clips, (size_t)clips_count * 16);
    }
    BOOL uses_time = NO;
    for (uint32_t j = 0; j < cmd_idx; j++) {
        SofuuDrawCmd pc = cmds[j];
        if (pc.count == 0) continue;
        h = fnv1a_bytes(h, &pc, sizeof(pc));
        const void* buf = NULL;
        size_t stride = 0;
        uint32_t total = 0;
        switch (pc.kind) {
            case 0: buf = quads; stride = 80; total = quads_count; break;
            case 1: buf = ribbons; stride = 48; total = ribbons_count; break;
            case 2: buf = strokes; stride = 48; total = strokes_count; break;
            case 3: buf = glyphs; stride = 48; total = glyphs_count; break;
            case 4: buf = icons; stride = 64; total = icons_count; break;
            case 5: buf = effects; stride = 80; total = effects_count; uses_time = YES; break;
            case 6: buf = particles; stride = 32; total = particles_count; uses_time = YES; break;
            case 7: buf = backdrops; stride = 64; total = backdrops_count; break;
            default: break;
        }
        if (buf && stride > 0 && pc.start < total) {
            uint32_t avail = total - pc.start;
            uint32_t n = pc.count < avail ? pc.count : avail;
            const uint8_t* base = (const uint8_t*)buf + (size_t)pc.start * stride;
            h = fnv1a_bytes(h, base, (size_t)n * stride);
        }
    }
    if (uses_time && uniforms) {
        h = fnv1a_bytes(h, &uniforms->time_sec, sizeof(uniforms->time_sec));
    }
    return h;
}

/* Upload `data` into one slot of a persistent three-slot ring.
 *
 * The returned buffer is bound at `*offsetOut` (slot * stride), never at 0,
 * so the previous two frames' bytes stay intact while the GPU reads them.
 * Growing reallocates all three slots to the same rounded power-of-two
 * stride, which is what makes a steady-state 120 Hz stream allocation-free.
 *
 * The ring also shrinks: an overgrown slot is a high-water mark, and a
 * one-off 4 MiB table must not pin that memory for the renderer's lifetime.
 * `quietFrames` counts consecutive frames whose need is either zero or
 * below a quarter of the capacity; after SOFUU_UPLOAD_QUIET_FRAMES of them
 * the ring is reallocated at `max(4096, ceil_pow2(bytes))`. A frame that
 * needs its capacity resets the counter, so a single quiet frame cannot
 * trigger an allocate/grow cycle. */
enum {
    SOFUU_UPLOAD_RING_FLOOR = 4096,
    SOFUU_UPLOAD_QUIET_FRAMES = 8,
};

static NSUInteger upload_ring_capacity(NSUInteger bytes) {
    NSUInteger cap = SOFUU_UPLOAD_RING_FLOOR;
    while (cap < bytes) cap *= 2;
    return cap;
}

static id<MTLBuffer> upload_ring_alloc(id<MTLDevice> device, NSUInteger cap) {
    return [device newBufferWithLength:cap * 3
                               options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> ensure_upload_buffer(
    id<MTLDevice> device,
    id<MTLBuffer> buf,
    const void* data,
    NSUInteger bytes,
    NSUInteger slot,
    NSUInteger* offsetOut,
    NSUInteger* quietFrames
) {
    if (bytes == 0 || data == NULL) {
        if (offsetOut) *offsetOut = 0;
        /* An unused ring still ages: bursty instance types (backdrops,
         * particles) would otherwise keep their largest frame forever. */
        NSUInteger stride = buf ? buf.length / 3 : 0;
        if (buf && stride > SOFUU_UPLOAD_RING_FLOOR) {
            if (++(*quietFrames) >= SOFUU_UPLOAD_QUIET_FRAMES) {
                *quietFrames = 0;
                return upload_ring_alloc(device, SOFUU_UPLOAD_RING_FLOOR);
            }
        } else if (quietFrames) {
            *quietFrames = 0;
        }
        return buf;
    }
    NSUInteger stride = buf ? buf.length / 3 : 0;
    if (!buf || stride < bytes) {
        NSUInteger cap = upload_ring_capacity(bytes);
        buf = upload_ring_alloc(device, cap);
        stride = cap;
        if (quietFrames) *quietFrames = 0;
    } else if (stride / 4 > bytes) {
        if (++(*quietFrames) >= SOFUU_UPLOAD_QUIET_FRAMES) {
            *quietFrames = 0;
            NSUInteger cap = upload_ring_capacity(bytes);
            if (cap < stride) {
                buf = upload_ring_alloc(device, cap);
                stride = cap;
            }
        }
    } else if (quietFrames) {
        *quietFrames = 0;
    }
    NSUInteger offset = slot * stride;
    memcpy((uint8_t*)buf.contents + offset, data, bytes);
    if (offsetOut) *offsetOut = offset;
    return buf;
}

static SofuuMacWindow* create_renderer_on_device(
    id<MTLDevice> device,
    const char* msl_source_utf8,
    const uint8_t* msl_lib_bytes,
    size_t msl_lib_len,
    const uint8_t* atlas_pixels,
    uint32_t atlas_w,
    uint32_t atlas_h,
    const uint8_t* icon_pixels,
    uint32_t icon_w,
    uint32_t icon_h
) {
    @autoreleasepool {
        if (!device) return NULL;

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if (msl_lib_bytes && msl_lib_len > 0) {
            dispatch_data_t data = dispatch_data_create(
                msl_lib_bytes, msl_lib_len, dispatch_get_main_queue(), ^{});
            lib = [device newLibraryWithData:data error:&err];
            if (!lib) {
                NSLog(@"[sofuu-gpu] precompiled metallib rejected (%@); compiling source",
                      err);
            }
        }
        if (!lib) {
            NSString* src = [NSString stringWithUTF8String:msl_source_utf8];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            lib = [device newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) {
            NSLog(@"[sofuu-gpu] MSL compile error: %@", err);
            return NULL;
        }

        id<MTLRenderPipelineState> quadPipe = make_pipeline(device, lib, @"quad_vert", @"quad_frag", &err);
        id<MTLRenderPipelineState> ribbonPipe = make_pipeline(device, lib, @"ribbon_vert", @"ribbon_frag", &err);
        id<MTLRenderPipelineState> strokePipe = make_pipeline(device, lib, @"stroke_vert", @"stroke_frag", &err);
        id<MTLRenderPipelineState> glyphPipe = make_pipeline(device, lib, @"glyph_vert", @"glyph_frag", &err);
        id<MTLRenderPipelineState> spritePipe = make_pipeline(device, lib, @"sprite_vert", @"sprite_frag", &err);
        id<MTLRenderPipelineState> effectPipe = make_pipeline(device, lib, @"effect_vert", @"effect_frag", &err);
        id<MTLRenderPipelineState> particlePipe = make_pipeline(device, lib, @"particle_vert", @"particle_frag", &err);
        id<MTLRenderPipelineState> backdropPipe = make_pipeline(device, lib, @"backdrop_vert", @"backdrop_frag", &err);
        id<MTLComputePipelineState> blurDownPipe = make_compute_pipeline(device, lib, @"blur_downsample", &err);
        id<MTLComputePipelineState> blurKawasePipe = make_compute_pipeline(device, lib, @"blur_kawase", &err);
        if (!quadPipe || !ribbonPipe || !strokePipe || !glyphPipe || !spritePipe ||
            !backdropPipe || !blurDownPipe || !blurKawasePipe) {
            NSLog(@"[sofuu-gpu] pipeline creation failed: %@", err);
            return NULL;
        }
        if (!effectPipe || !particlePipe) {
            NSLog(@"[sofuu-gpu] [W_GPU_EFFECT_BYPASSED] effect/particle pipeline unavailable; those passes are bypassed");
        }

        MTLTextureDescriptor* texDesc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                         width:atlas_w
                                        height:atlas_h
                                     mipmapped:NO];
        texDesc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> atlasTex = [device newTextureWithDescriptor:texDesc];
        [atlasTex replaceRegion:MTLRegionMake2D(0, 0, atlas_w, atlas_h)
                    mipmapLevel:0
                      withBytes:atlas_pixels
                    bytesPerRow:atlas_w];

        id<MTLTexture> iconTex = nil;
        if (icon_pixels && icon_w > 0 && icon_h > 0) {
            MTLTextureDescriptor* iconDesc = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                             width:icon_w
                                            height:icon_h
                                         mipmapped:NO];
            iconDesc.usage = MTLTextureUsageShaderRead;
            iconTex = [device newTextureWithDescriptor:iconDesc];
            [iconTex replaceRegion:MTLRegionMake2D(0, 0, icon_w, icon_h)
                       mipmapLevel:0
                         withBytes:icon_pixels
                       bytesPerRow:icon_w];
        }

        MTLTextureDescriptor* emojiDesc = [[MTLTextureDescriptor alloc] init];
        emojiDesc.textureType = MTLTextureType2DArray;
        emojiDesc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        emojiDesc.width = 1;
        emojiDesc.height = 1;
        emojiDesc.arrayLength = 1;
        emojiDesc.mipmapLevelCount = 1;
        emojiDesc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> emojiTex = [device newTextureWithDescriptor:emojiDesc];
        uint8_t emoji_blank[4] = {0, 0, 0, 0};
        [emojiTex replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
                    mipmapLevel:0
                          slice:0
                      withBytes:emoji_blank
                    bytesPerRow:4
                  bytesPerImage:4];

        id<MTLTexture> imageTex = [device newTextureWithDescriptor:emojiDesc];
        [imageTex replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
                    mipmapLevel:0
                          slice:0
                      withBytes:emoji_blank
                    bytesPerRow:4
                  bytesPerImage:4];

        MTLSamplerDescriptor* sampDesc = [[MTLSamplerDescriptor alloc] init];
        sampDesc.minFilter = MTLSamplerMinMagFilterLinear;
        sampDesc.magFilter = MTLSamplerMinMagFilterLinear;
        sampDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
        sampDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
        id<MTLSamplerState> atlasSampler = [device newSamplerStateWithDescriptor:sampDesc];

        SofuuMacWindow* r = [[SofuuMacWindow alloc] init];
        r.device = device;
        r.queue = [device newCommandQueue];
        r.quadPipeline = quadPipe;
        r.ribbonPipeline = ribbonPipe;
        r.strokePipeline = strokePipe;
        r.glyphPipeline = glyphPipe;
        r.spritePipeline = spritePipe;
        r.effectPipeline = effectPipe;
        r.particlePipeline = particlePipe;
        r.backdropPipeline = backdropPipe;
        r.effectsBypassed = (effectPipe == nil || particlePipe == nil);
        r.blurDownPipeline = blurDownPipe;
        r.blurKawasePipeline = blurKawasePipe;
        r.atlasTexture = atlasTex;
        r.iconTexture = iconTex;
        r.emojiTexture = emojiTex;
        r.imageTexture = imageTex;
        r.imagePageCount = 0;
        r.atlasSampler = atlasSampler;
        r.blurSlots = [NSMutableArray arrayWithCapacity:kSofuuMaxCachedBackdrops];
        return r;
    }
}

static SofuuMacWindow* create_renderer(
    const char* msl_source_utf8,
    const uint8_t* msl_lib_bytes,
    size_t msl_lib_len,
    const uint8_t* atlas_pixels,
    uint32_t atlas_w,
    uint32_t atlas_h,
    const uint8_t* icon_pixels,
    uint32_t icon_w,
    uint32_t icon_h
) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return NULL;
    return create_renderer_on_device(device, msl_source_utf8, msl_lib_bytes, msl_lib_len,
                                     atlas_pixels, atlas_w, atlas_h,
                                     icon_pixels, icon_w, icon_h);
}

#if TARGET_OS_OSX

void* sofuu_macos_create_window_ex(
    const char* title_utf8,
    float width,
    float height,
    float min_w,
    float min_h,
    int decorations,
    int resizable,
    float scale_cap,
    float corner_radius,
    int strip,
    const char* platform_utf8,
    const char* device_utf8,
    const char* profiles_json,
    const char* msl_source_utf8,
    const uint8_t* msl_lib_bytes,
    size_t msl_lib_len,
    const uint8_t* atlas_pixels,
    uint32_t atlas_w,
    uint32_t atlas_h,
    const uint8_t* icon_pixels,
    uint32_t icon_w,
    uint32_t icon_h,
    SofuuEventCallback cb,
    void* user_ctx,
    SofuuStripCallback strip_cb,
    void* strip_ctx
) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        [NSApp finishLaunching];

        SofuuMacWindow* handle = create_renderer(
            msl_source_utf8, msl_lib_bytes, msl_lib_len,
            atlas_pixels, atlas_w, atlas_h,
            icon_pixels, icon_w, icon_h);
        if (!handle) return NULL;
        id<MTLDevice> device = handle.device;

        CGFloat screenW = MAX(200.0f, width);
        CGFloat screenH = MAX(160.0f, height);
        BOOL wantsStrip = (strip && strip_cb) ? YES : NO;
        BOOL stripOnTop = NO;
        CGFloat contentW = screenW;
        CGFloat contentH = screenH;
        if (wantsStrip) {
            NSString* platform = platform_utf8 ? [NSString stringWithUTF8String:platform_utf8] : @"";
            BOOL desktop = [platform isEqualToString:@"macos"] ||
                           [platform isEqualToString:@"windows"] ||
                           [platform isEqualToString:@"linux"];
            stripOnTop = NO;
            if (desktop && screenW >= kSofuuStripTopMinWidth) {
                NSScreen* screen = [NSScreen mainScreen];
                CGFloat probeH = screenH + kSofuuStripGap + kSofuuStripTopHeight;
                if (!screen || probeH <= screen.visibleFrame.size.height) {
                    stripOnTop = YES;
                }
            }
            if (stripOnTop) {
                contentW = screenW;
                contentH = screenH + kSofuuStripGap + kSofuuStripTopHeight;
            } else {
                contentW = screenW + kSofuuStripGap + kSofuuStripWidth;
                contentH = MAX(screenH, kSofuuStripHeight);
            }
        }
        NSRect frame = NSMakeRect(0, 0, contentW, contentH);
        NSWindowStyleMask style;
        if (decorations) {
            style = NSWindowStyleMaskTitled |
                    NSWindowStyleMaskClosable |
                    NSWindowStyleMaskMiniaturizable |
                    NSWindowStyleMaskFullSizeContentView;
            if (resizable) style |= NSWindowStyleMaskResizable;
        } else {
            style = NSWindowStyleMaskBorderless;
        }
        NSWindow* window = [[NSWindow alloc] initWithContentRect:frame
                                                       styleMask:style
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        window.releasedWhenClosed = NO;
        window.title = title_utf8 ? [NSString stringWithUTF8String:title_utf8] : @"";
        window.titleVisibility = NSWindowTitleHidden;
        window.titlebarAppearsTransparent = YES;
        if (@available(macOS 11.0, *)) {
            window.titlebarSeparatorStyle = NSTitlebarSeparatorStyleNone;
        }
        window.backgroundColor = [NSColor clearColor];
        window.opaque = NO;
        window.hasShadow = YES;
        if (resizable) {
            window.contentMinSize = NSMakeSize(MAX(200.0f, min_w), MAX(160.0f, min_h));
        }
        window.acceptsMouseMovedEvents = YES;
        [window center];
        NSLog(@"[sofuu-gpu] window %.0fx%.0f screen %.0fx%.0f strip=%d%@ decorations=%d resizable=%d scale_cap=%.2f",
              contentW, contentH, screenW, screenH, wantsStrip,
              stripOnTop ? @" top" : @" right", decorations, resizable, scale_cap);

        NSRect screenFrame = NSMakeRect(0, 0, screenW, screenH);
        if (wantsStrip && !stripOnTop) {
            screenFrame.origin.y = contentH - screenH;
        }
        SofuuMetalView* view = [[SofuuMetalView alloc] initWithFrame:screenFrame];
        view.autoresizingMask = NSViewNotSizable;
        view.wantsLayer = YES;
        view.callback = cb;
        view.userCtx = user_ctx;

        CAMetalLayer* metalLayer = (CAMetalLayer*)view.layer;
        metalLayer.device = device;
        metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        // Backdrop snapshots require blitting from the drawable into the blur chain.
        metalLayer.framebufferOnly = NO;
        metalLayer.presentsWithTransaction = NO;
        metalLayer.opaque = NO;
        metalLayer.cornerRadius = MAX(0.0f, corner_radius);
        metalLayer.masksToBounds = YES;
        if (@available(macOS 10.15, *)) {
            metalLayer.cornerCurve = kCACornerCurveContinuous;
        }
        CGFloat scale = window.backingScaleFactor > 0.0 ? window.backingScaleFactor : 1.0;
        if (scale_cap > 0.0f) scale = MIN(scale, (CGFloat)scale_cap);
        metalLayer.contentsScale = scale;
        metalLayer.drawableSize = CGSizeMake(screenW * scale, screenH * scale);

        SofuuWindowDelegate* delegate = [[SofuuWindowDelegate alloc] init];
        delegate.closed = NO;
        delegate.callback = cb;
        delegate.userCtx = user_ctx;
        window.delegate = delegate;
        NSView* rootView = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, contentW, contentH)];
        rootView.wantsLayer = YES;
        rootView.layer.backgroundColor = [NSColor clearColor].CGColor;
        rootView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        window.contentView = rootView;
        [rootView addSubview:view];

        [window makeKeyAndOrderFront:nil];
        [window makeFirstResponder:view];
        [NSApp activateIgnoringOtherApps:YES];

        if (wantsStrip) {
            g_stripController = [[SofuuStripController alloc]
                initWithWindow:window
                    screenView:view
                  profilesJSON:profiles_json
                      platform:platform_utf8
                        device:device_utf8
                      callback:strip_cb
                       userCtx:strip_ctx
                    stripOnTop:stripOnTop];
            NSSize content = window.contentView.bounds.size;
            NSLog(@"[sofuu-gpu] strip attached inside window (%@) screen %.0fx%.0f content %.0fx%.0f",
                  stripOnTop ? @"top" : @"right", screenW, screenH,
                  content.width, content.height);
        }

        handle.window = window;
        handle.view = view;
        handle.delegate = delegate;
        handle.metalLayer = metalLayer;
        return (__bridge_retained void*)handle;
    }
}

void* sofuu_macos_create_window(
    const char* title_utf8,
    float width,
    float height,
    float min_w,
    float min_h,
    const char* msl_source_utf8,
    const uint8_t* atlas_pixels,
    uint32_t atlas_w,
    uint32_t atlas_h,
    SofuuEventCallback cb,
    void* user_ctx
) {
    return sofuu_macos_create_window_ex(
        title_utf8, width, height, min_w, min_h,
        1, 1, 0.0f, 18.0f, 0,
        NULL, NULL, NULL,
        msl_source_utf8, NULL, 0, atlas_pixels, atlas_w, atlas_h,
        NULL, 0, 0,
        cb, user_ctx, NULL, NULL);
}

void sofuu_macos_destroy_window(void* winPtr) {
    if (!winPtr) return;
    @autoreleasepool {
        SofuuMacWindow* win = (__bridge_transfer SofuuMacWindow*)winPtr;
        g_stripController = nil;
        win.view.callback = NULL;
        win.delegate.callback = NULL;
        if (win.window) {
            if (!win.delegate.closed) {
                [win.window close];
            }
            win.window.delegate = nil;
            win.window.contentView = nil;
        }
        win.clipBuf = nil;
        win.quadBuf = nil;
        win.ribbonBuf = nil;
        win.strokeBuf = nil;
        win.glyphBuf = nil;
        win.iconBuf = nil;
        win.effectBuf = nil;
        win.particleBuf = nil;
        win.backdropBuf = nil;
        [win.blurSlots removeAllObjects];
        win.atlasSampler = nil;
        win.atlasTexture = nil;
        win.iconTexture = nil;
        win.quadPipeline = nil;
        win.ribbonPipeline = nil;
        win.strokePipeline = nil;
        win.glyphPipeline = nil;
        win.effectPipeline = nil;
        win.particlePipeline = nil;
        win.backdropPipeline = nil;
        win.blurDownPipeline = nil;
        win.blurKawasePipeline = nil;
        win.queue = nil;
        win.device = nil;
        win.metalLayer = nil;
        win.view = nil;
        win.delegate = nil;
        win.window = nil;
    }
}

void sofuu_macos_wake(void) {
    @autoreleasepool {
        if (!NSApp) return;
        NSEvent* wake = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                           location:NSZeroPoint
                                      modifierFlags:0
                                          timestamp:0
                                       windowNumber:0
                                            context:nil
                                            subtype:0
                                              data1:0
                                              data2:0];
        [NSApp postEvent:wake atStart:NO];
    }
}

int sofuu_macos_get_window_geometry(void* winPtr, float* out) {
    if (!winPtr || !out) return 0;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    NSWindow* window = win.window;
    if (!window || !win.view) return 0;

    NSRect content = [window contentRectForFrameRect:window.frame];
    NSRect screen = win.view.frame;
    NSRect strip = NSZeroRect;
    BOOL collapsed = NO;
    if (g_stripController) {
        SofuuStripController* ctl = (SofuuStripController*)g_stripController;
        if (ctl.stripView) strip = ctl.stripView.frame;
        collapsed = ctl.collapsed;
    }
    NSScreen* host = window.screen ?: [NSScreen mainScreen];
    NSRect visible = host ? host.visibleFrame : NSZeroRect;

    out[0] = (float)content.origin.x;
    out[1] = (float)content.origin.y;
    out[2] = (float)content.size.width;
    out[3] = (float)content.size.height;
    out[4] = (float)screen.origin.x;
    out[5] = (float)screen.origin.y;
    out[6] = (float)screen.size.width;
    out[7] = (float)screen.size.height;
    out[8] = (float)strip.origin.x;
    out[9] = (float)strip.origin.y;
    out[10] = (float)strip.size.width;
    out[11] = (float)strip.size.height;
    out[12] = (float)visible.origin.x;
    out[13] = (float)visible.origin.y;
    out[14] = (float)visible.size.width;
    out[15] = (float)visible.size.height;
    out[16] = collapsed ? 1.0f : 0.0f;
    return 1;
}

void sofuu_macos_get_metrics(void* winPtr, float* out_w, float* out_h, float* out_scale) {
    if (!winPtr) return;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    CGSize sz = win.view.bounds.size;
    CGFloat scale = win.window.backingScaleFactor;
    if (scale < 1.0) scale = 1.0;
    *out_w = (float)sz.width;
    *out_h = (float)sz.height;
    *out_scale = (float)scale;
}

#endif /* TARGET_OS_OSX */

/* Re-upload the dynamic glyph atlas after runtime fallback packing grew it.
 * The texture is recreated only when the dimensions changed: UVs are stored
 * normalized, so a taller atlas needs a matching R8 texture, while same-size
 * updates can replace the texel region in place. */
void sofuu_macos_update_atlas(void* winPtr, const uint8_t* pixels, uint32_t w, uint32_t h) {
    if (!winPtr || !pixels || w == 0 || h == 0) return;
    @autoreleasepool {
        SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
        id<MTLDevice> device = win.device;
        if (!device) return;
        id<MTLTexture> tex = win.atlasTexture;
        if (!tex || tex.width != w || tex.height != h) {
            MTLTextureDescriptor* desc = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                             width:w
                                            height:h
                                         mipmapped:NO];
            desc.usage = MTLTextureUsageShaderRead;
            tex = [device newTextureWithDescriptor:desc];
            win.atlasTexture = tex;
        }
        if (!tex) return;
        [tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
               mipmapLevel:0
                 withBytes:pixels
               bytesPerRow:w];
        win.atlasRevision += 1;
        invalidate_blur_cache(win);
    }
}

/* Re-upload the paged RGBA8 colour-emoji atlas as a 2D texture array.
 * `layers` is the page count; a new page count recreates the texture, and a
 * same-count update replaces all layers in place. */
void sofuu_macos_update_emoji(
    void* winPtr,
    const uint8_t* pixels,
    uint32_t w,
    uint32_t h,
    uint32_t layers
) {
    if (!winPtr || !pixels || w == 0 || h == 0 || layers == 0) return;
    @autoreleasepool {
        SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
        id<MTLDevice> device = win.device;
        if (!device) return;
        id<MTLTexture> tex = win.emojiTexture;
        if (!tex || tex.width != w || tex.height != h || tex.arrayLength != layers) {
            MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
            desc.textureType = MTLTextureType2DArray;
            desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
            desc.width = w;
            desc.height = h;
            desc.arrayLength = layers;
            desc.mipmapLevelCount = 1;
            desc.usage = MTLTextureUsageShaderRead;
            tex = [device newTextureWithDescriptor:desc];
            win.emojiTexture = tex;
        }
        if (!tex) return;
        [tex replaceRegion:MTLRegionMake3D(0, 0, 0, w, h, layers)
               mipmapLevel:0
                     slice:0
                 withBytes:pixels
               bytesPerRow:(NSUInteger)w * 4
             bytesPerImage:(NSUInteger)w * (NSUInteger)h * 4];
        win.atlasRevision += 1;
        invalidate_blur_cache(win);
    }
}

/* Upload all RGBA8 image-atlas pages (`tex_id = 1 + slice`). */
int sofuu_macos_update_images(
    void* winPtr,
    const uint8_t* pixels,
    uint32_t w,
    uint32_t h,
    uint32_t layers
) {
    if (!winPtr) return -1;
    if (layers == 0 || !pixels || w == 0 || h == 0) {
        SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
        win.imagePageCount = 0;
        return 0;
    }
    @autoreleasepool {
        SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
        id<MTLDevice> device = win.device;
        if (!device) return -1;
        id<MTLTexture> tex = win.imageTexture;
        if (!tex || tex.width != w || tex.height != h || tex.arrayLength != layers) {
            MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
            desc.textureType = MTLTextureType2DArray;
            desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
            desc.width = w;
            desc.height = h;
            desc.arrayLength = layers;
            desc.mipmapLevelCount = 1;
            desc.usage = MTLTextureUsageShaderRead;
            tex = [device newTextureWithDescriptor:desc];
            if (!tex) return -2;
            win.imageTexture = tex;
        }
        [tex replaceRegion:MTLRegionMake3D(0, 0, 0, w, h, layers)
               mipmapLevel:0
                     slice:0
                 withBytes:pixels
               bytesPerRow:(NSUInteger)w * 4
             bytesPerImage:(NSUInteger)w * (NSUInteger)h * 4];
        win.imagePageCount = layers;
        win.atlasRevision += 1;
        invalidate_blur_cache(win);
        return 0;
    }
}

/* Upload a single page or dirty sub-rect into the RGBA8 image-atlas array. */
int sofuu_macos_update_image_slice(
    void* winPtr,
    uint32_t page_index,
    uint32_t page_w,
    uint32_t page_h,
    uint32_t total_pages,
    uint32_t dx,
    uint32_t dy,
    uint32_t dw,
    uint32_t dh,
    const uint8_t* page_pixels
) {
    if (!winPtr || !page_pixels || page_w == 0 || page_h == 0 || total_pages == 0) return -1;
    if (page_index >= total_pages || dx + dw > page_w || dy + dh > page_h) return -2;
    @autoreleasepool {
        SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
        id<MTLDevice> device = win.device;
        if (!device) return -1;
        id<MTLTexture> tex = win.imageTexture;
        if (!tex || tex.width != page_w || tex.height != page_h || tex.arrayLength != total_pages) {
            MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
            desc.textureType = MTLTextureType2DArray;
            desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
            desc.width = page_w;
            desc.height = page_h;
            desc.arrayLength = total_pages;
            desc.mipmapLevelCount = 1;
            desc.usage = MTLTextureUsageShaderRead;
            tex = [device newTextureWithDescriptor:desc];
            if (!tex) return -3;
            win.imageTexture = tex;
            dx = 0;
            dy = 0;
            dw = page_w;
            dh = page_h;
        }
        if (dw == 0 || dh == 0) return 0;
        const size_t stride = (size_t)page_w * 4;
        const uint8_t* src = page_pixels + (size_t)dy * stride + (size_t)dx * 4;
        [tex replaceRegion:MTLRegionMake2D(dx, dy, dw, dh)
               mipmapLevel:0
                     slice:page_index
                 withBytes:src
               bytesPerRow:stride
             bytesPerImage:stride * (size_t)page_h];
        win.imagePageCount = total_pages;
        win.atlasRevision += 1;
        invalidate_blur_cache(win);
        return 0;
    }
}

uint32_t sofuu_macos_image_page_count(void* winPtr) {
    if (!winPtr) return 0;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    return win.imagePageCount;
}

void sofuu_macos_blur_cache_stats(void* winPtr, uint64_t* hitsOut, uint64_t* missesOut) {
    if (!winPtr) return;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    if (hitsOut) *hitsOut = win.blurCacheHits;
    if (missesOut) *missesOut = win.blurCacheMisses;
}

/* Returns 1 once when effect/particle passes were bypassed after a shader failure. */
int sofuu_macos_take_effect_bypass(void* winPtr) {
    if (!winPtr) return 0;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    int was = win.effectsBypassed ? 1 : 0;
    win.effectsBypassed = NO;
    return was;
}

/* Drop the cached static backdrop blur textures (VRAM pressure retry path). */
void sofuu_macos_purge_blur_cache(void* winPtr) {
    if (!winPtr) return;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    invalidate_blur_cache(win);
}

static int render_drawlist(
    SofuuMacWindow* win,
    id<MTLTexture> target,
    id<CAMetalDrawable> drawable,
    int wait_for_completion,
    id<MTLBuffer> readback,
    const SofuuFrameUniforms* uniforms,
    const void* clips,
    uint32_t clips_count,
    const void* quads,
    uint32_t quads_count,
    const void* ribbons,
    uint32_t ribbons_count,
    const void* strokes,
    uint32_t strokes_count,
    const void* glyphs,
    uint32_t glyphs_count,
    const void* icons,
    uint32_t icons_count,
    const void* effects,
    uint32_t effects_count,
    const void* particles,
    uint32_t particles_count,
    const void* backdrops,
    uint32_t backdrops_count,
    const SofuuDrawCmd* cmds,
    uint32_t cmds_count
) {
    if (!win || !target) return -1;
    @autoreleasepool {
        /* Pick the upload slot for THIS frame, then make sure the command
         * buffer that last owned it has completed before overwriting its
         * bytes. Checking the 3-deep ring is a no-op in steady state (the
         * GPU is typically 1-2 frames behind) but turns a would-be data race
         * into a bounded wait under a stall. */
        if (!win.uploadCommands) {
            win.uploadCommands = [NSMutableArray arrayWithCapacity:3];
            for (NSUInteger s = 0; s < 3; s++) [win.uploadCommands addObject:[NSNull null]];
        }
        NSUInteger slot = win.uploadSlot % 3;
        win.uploadSlot = (slot + 1) % 3;
        id prior = [win.uploadCommands objectAtIndex:slot];
        if (prior != [NSNull null]) {
            [prior waitUntilCompleted];
        }
        NSUInteger clipOff = 0, quadOff = 0, ribbonOff = 0, strokeOff = 0;
        NSUInteger glyphOff = 0, iconOff = 0, effectOff = 0, particleOff = 0, backdropOff = 0;
        /* Always tick all nine rings, even at count 0: the quiet-frame
         * counter is what lets an unused ring give its watermark back. */
        win.clipBuf = ensure_upload_buffer(win.device, win.clipBuf, clips, (NSUInteger)clips_count * 16, slot, &clipOff, [win uploadQuietSlot:0]);
        win.quadBuf = ensure_upload_buffer(win.device, win.quadBuf, quads, (NSUInteger)quads_count * 80, slot, &quadOff, [win uploadQuietSlot:1]);
        win.ribbonBuf = ensure_upload_buffer(win.device, win.ribbonBuf, ribbons, (NSUInteger)ribbons_count * 48, slot, &ribbonOff, [win uploadQuietSlot:2]);
        win.strokeBuf = ensure_upload_buffer(win.device, win.strokeBuf, strokes, (NSUInteger)strokes_count * 48, slot, &strokeOff, [win uploadQuietSlot:3]);
        win.glyphBuf = ensure_upload_buffer(win.device, win.glyphBuf, glyphs, (NSUInteger)glyphs_count * 48, slot, &glyphOff, [win uploadQuietSlot:4]);
        win.iconBuf = ensure_upload_buffer(win.device, win.iconBuf, icons, (NSUInteger)icons_count * 64, slot, &iconOff, [win uploadQuietSlot:5]);
        win.effectBuf = ensure_upload_buffer(win.device, win.effectBuf, effects, (NSUInteger)effects_count * 80, slot, &effectOff, [win uploadQuietSlot:6]);
        win.particleBuf = ensure_upload_buffer(win.device, win.particleBuf, particles, (NSUInteger)particles_count * 32, slot, &particleOff, [win uploadQuietSlot:7]);
        win.backdropBuf = ensure_upload_buffer(win.device, win.backdropBuf, backdrops, (NSUInteger)backdrops_count * 64, slot, &backdropOff, [win uploadQuietSlot:8]);

        id<MTLBuffer> clipB = clips_count > 0 ? win.clipBuf : nil;
        id<MTLBuffer> quadB = quads_count > 0 ? win.quadBuf : nil;
        id<MTLBuffer> ribbonB = ribbons_count > 0 ? win.ribbonBuf : nil;
        id<MTLBuffer> strokeB = strokes_count > 0 ? win.strokeBuf : nil;
        id<MTLBuffer> glyphB = glyphs_count > 0 ? win.glyphBuf : nil;
        id<MTLBuffer> iconB = icons_count > 0 ? win.iconBuf : nil;
        id<MTLBuffer> effectB = effects_count > 0 ? win.effectBuf : nil;
        id<MTLBuffer> particleB = particles_count > 0 ? win.particleBuf : nil;
        id<MTLBuffer> backdropB = backdrops_count > 0 ? win.backdropBuf : nil;

        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);

        id<MTLCommandBuffer> cmd = [win.queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];

        void (^bind_common)(id<MTLRenderCommandEncoder>) = ^(id<MTLRenderCommandEncoder> e) {
            [e setVertexBytes:uniforms length:sizeof(SofuuFrameUniforms) atIndex:0];
            [e setFragmentBytes:uniforms length:sizeof(SofuuFrameUniforms) atIndex:0];
            if (clipB) {
                [e setFragmentBuffer:clipB offset:clipOff atIndex:1];
            }
            [e setFragmentTexture:win.atlasTexture atIndex:0];
            [e setFragmentSamplerState:win.atlasSampler atIndex:0];
            [e setFragmentTexture:win.emojiTexture atIndex:1];
            [e setFragmentSamplerState:win.atlasSampler atIndex:1];
        };
        bind_common(enc);

        uint32_t last_kind = 0xffffffffu;
        SofuuFrameUniforms iconUniforms = *uniforms;
        if (win.iconTexture) {
            iconUniforms.atlas_size[0] = (float)win.iconTexture.width;
            iconUniforms.atlas_size[1] = (float)win.iconTexture.height;
        }
        BOOL using_icons = NO;
        for (uint32_t i = 0; i < cmds_count; i++) {
            SofuuDrawCmd dc = cmds[i];
            if (dc.count == 0) continue;

            if (dc.kind != 4 && using_icons) {
                [enc setFragmentTexture:win.atlasTexture atIndex:0];
                [enc setFragmentTexture:win.emojiTexture atIndex:1];
                [enc setFragmentBytes:uniforms length:sizeof(SofuuFrameUniforms) atIndex:0];
                using_icons = NO;
            }

            if (dc.kind == 7) {
                if (!backdropB || !win.blurDownPipeline || !win.blurKawasePipeline) {
                    continue;
                }
                ensure_blur_textures(win, target.width, target.height);

                float blur_scale = 1.0f;
                if (backdrops && dc.start < backdrops_count) {
                    const SofuuBackdropRegion* regions =
                        (const SofuuBackdropRegion*)backdrops;
                    blur_scale = regions[dc.start].params[0] / 18.0f;
                    if (blur_scale < 0.5f) blur_scale = 0.5f;
                    if (blur_scale > 3.0f) blur_scale = 3.0f;
                }

                uint64_t blur_key = compute_backdrop_cache_key(
                    win,
                    (uint32_t)target.width,
                    (uint32_t)target.height,
                    blur_scale,
                    i,
                    uniforms,
                    clips, clips_count,
                    quads, quads_count,
                    ribbons, ribbons_count,
                    strokes, strokes_count,
                    glyphs, glyphs_count,
                    icons, icons_count,
                    effects, effects_count,
                    particles, particles_count,
                    backdrops, backdrops_count,
                    cmds
                );
                SofuuBlurSlot* blur_slot = blur_slot_for_key(
                    win, (NSUInteger)target.width, (NSUInteger)target.height, blur_key);
                BOOL cache_hit = blur_slot.valid;

                if (!cache_hit) {
                    [enc endEncoding];

                    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                    [blit copyFromTexture:target
                              sourceSlice:0
                              sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake(target.width, target.height, 1)
                                toTexture:blur_slot.snapshotTexture
                         destinationSlice:0
                         destinationLevel:0
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    [blit endEncoding];

                    NSUInteger hw = MAX(1, target.width / 2);
                    NSUInteger hh = MAX(1, target.height / 2);
                    MTLSize threads = MTLSizeMake(8, 8, 1);
                    MTLSize groups = MTLSizeMake((hw + 7) / 8, (hh + 7) / 8, 1);

                    id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
                    [ce setComputePipelineState:win.blurDownPipeline];
                    [ce setTexture:blur_slot.snapshotTexture atIndex:0];
                    [ce setTexture:blur_slot.blurTextureA atIndex:1];
                    [ce setSamplerState:win.atlasSampler atIndex:0];
                    [ce dispatchThreadgroups:groups threadsPerThreadgroup:threads];

                    float offset = 1.5f * blur_scale;
                    [ce setComputePipelineState:win.blurKawasePipeline];
                    [ce setTexture:blur_slot.blurTextureA atIndex:0];
                    [ce setTexture:blur_slot.blurTextureB atIndex:1];
                    [ce setBytes:&offset length:sizeof(offset) atIndex:0];
                    [ce dispatchThreadgroups:groups threadsPerThreadgroup:threads];

                    offset = 2.5f * blur_scale;
                    [ce setTexture:blur_slot.blurTextureB atIndex:0];
                    [ce setTexture:blur_slot.blurTextureA atIndex:1];
                    [ce setBytes:&offset length:sizeof(offset) atIndex:0];
                    [ce dispatchThreadgroups:groups threadsPerThreadgroup:threads];
                    [ce endEncoding];

                    MTLRenderPassDescriptor* resume = [MTLRenderPassDescriptor renderPassDescriptor];
                    resume.colorAttachments[0].texture = target;
                    resume.colorAttachments[0].loadAction = MTLLoadActionLoad;
                    resume.colorAttachments[0].storeAction = MTLStoreActionStore;
                    enc = [cmd renderCommandEncoderWithDescriptor:resume];
                    bind_common(enc);

                    blur_slot.key = blur_key;
                    blur_slot.valid = YES;
                }

                [enc setRenderPipelineState:win.backdropPipeline];
                [enc setVertexBuffer:backdropB offset:backdropOff + (NSUInteger)dc.start * 64 atIndex:1];
                [enc setFragmentTexture:blur_slot.blurTextureA atIndex:0];
                [enc setFragmentSamplerState:win.atlasSampler atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:6
                      instanceCount:1];
                [enc setFragmentTexture:win.atlasTexture atIndex:0];
                [enc setFragmentTexture:win.emojiTexture atIndex:1];
                using_icons = NO;
                last_kind = 0xffffffffu;
                continue;
            }

            if (dc.kind == 5 && effectB && win.effectPipeline) {
                if (last_kind != 5) {
                    [enc setRenderPipelineState:win.effectPipeline];
                    last_kind = 5;
                }
                [enc setVertexBuffer:effectB offset:effectOff + (NSUInteger)dc.start * 80 atIndex:1];
            } else if (dc.kind == 6 && particleB && win.particlePipeline) {
                if (last_kind != 6) {
                    [enc setRenderPipelineState:win.particlePipeline];
                    last_kind = 6;
                }
                [enc setVertexBuffer:particleB offset:particleOff + (NSUInteger)dc.start * 32 atIndex:1];
            } else if (dc.kind == 0 && quadB) {
                if (last_kind != 0) {
                    [enc setRenderPipelineState:win.quadPipeline];
                    last_kind = 0;
                }
                [enc setVertexBuffer:quadB offset:quadOff + (NSUInteger)dc.start * 80 atIndex:1];
            } else if (dc.kind == 1 && ribbonB) {
                if (last_kind != 1) {
                    [enc setRenderPipelineState:win.ribbonPipeline];
                    last_kind = 1;
                }
                [enc setVertexBuffer:ribbonB offset:ribbonOff + (NSUInteger)dc.start * 48 atIndex:1];
            } else if (dc.kind == 2 && strokeB) {
                if (last_kind != 2) {
                    [enc setRenderPipelineState:win.strokePipeline];
                    last_kind = 2;
                }
                [enc setVertexBuffer:strokeB offset:strokeOff + (NSUInteger)dc.start * 48 atIndex:1];
            } else if (dc.kind == 3 && glyphB) {
                if (last_kind != 3) {
                    [enc setRenderPipelineState:win.glyphPipeline];
                    last_kind = 3;
                }
                [enc setVertexBuffer:glyphB offset:glyphOff + (NSUInteger)dc.start * 48 atIndex:1];
            } else if (dc.kind == 4 && iconB && win.spritePipeline) {
                if (last_kind != 4) {
                    [enc setRenderPipelineState:win.spritePipeline];
                    last_kind = 4;
                }
                [enc setVertexBuffer:iconB offset:iconOff + (NSUInteger)dc.start * 64 atIndex:1];
                if (!using_icons) {
                    if (win.iconTexture) {
                        [enc setFragmentTexture:win.iconTexture atIndex:0];
                    }
                    if (win.imageTexture) {
                        [enc setFragmentTexture:win.imageTexture atIndex:1];
                    }
                    [enc setFragmentBytes:&iconUniforms
                                   length:sizeof(SofuuFrameUniforms)
                                  atIndex:0];
                    using_icons = YES;
                }
            } else {
                continue;
            }

            [enc drawPrimitives:MTLPrimitiveTypeTriangle
                    vertexStart:0
                    vertexCount:6
                  instanceCount:dc.count];
        }

        [enc endEncoding];
        if (readback) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromTexture:target
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(target.width, target.height, 1)
                         toBuffer:readback
                destinationOffset:0
           destinationBytesPerRow:(NSUInteger)target.width * 4
         destinationBytesPerImage:(NSUInteger)target.width * 4 * target.height];
            [blit endEncoding];
        }
        if (drawable) {
            [cmd presentDrawable:drawable];
        }
        [cmd commit];
        /* Record ownership of this slot before returning, so the next reuse
         * waits on exactly the submission that wrote those bytes. */
        [win.uploadCommands replaceObjectAtIndex:slot withObject:cmd];
        if (wait_for_completion) {
            [cmd waitUntilCompleted];
            if (cmd.status == MTLCommandBufferStatusError) return -2;
        }
        return 0;
    }
}

#if TARGET_OS_OSX

void sofuu_macos_render(
    void* winPtr,
    const SofuuFrameUniforms* uniforms,
    const void* clips,
    uint32_t clips_count,
    const void* quads,
    uint32_t quads_count,
    const void* ribbons,
    uint32_t ribbons_count,
    const void* strokes,
    uint32_t strokes_count,
    const void* glyphs,
    uint32_t glyphs_count,
    const void* icons,
    uint32_t icons_count,
    const void* effects,
    uint32_t effects_count,
    const void* particles,
    uint32_t particles_count,
    const void* backdrops,
    uint32_t backdrops_count,
    const SofuuDrawCmd* cmds,
    uint32_t cmds_count
) {
    if (!winPtr) return;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    if (!win.metalLayer || win.delegate.closed) return;
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [win.metalLayer nextDrawable];
        if (!drawable) return;
        render_drawlist(
            win, drawable.texture, drawable, 0, nil, uniforms,
            clips, clips_count, quads, quads_count,
            ribbons, ribbons_count, strokes, strokes_count,
            glyphs, glyphs_count, icons, icons_count, effects, effects_count,
            particles, particles_count, backdrops, backdrops_count,
            cmds, cmds_count);
    }
}

int sofuu_macos_strip_panel_size(void* winPtr, float* out) {
    (void)winPtr;
    if (!out) return 0;
    SofuuStripController* ctl = (SofuuStripController*)g_stripController;
    if (!ctl || !ctl.panelView || ctl.panelView.hidden || ctl.collapsed ||
        ctl.panelView.isHiddenOrHasHiddenAncestor) {
        return 0;
    }
    NSSize size = ctl.panelView.bounds.size;
    if (size.width < 1.0 || size.height < 1.0) return 0;
    out[0] = (float)size.width;
    out[1] = (float)size.height;
    return 1;
}

void sofuu_macos_strip_render_panel(
    void* winPtr,
    const SofuuFrameUniforms* uniforms,
    const void* clips,
    uint32_t clips_count,
    const void* quads,
    uint32_t quads_count,
    const void* ribbons,
    uint32_t ribbons_count,
    const void* strokes,
    uint32_t strokes_count,
    const void* glyphs,
    uint32_t glyphs_count,
    const void* icons,
    uint32_t icons_count,
    const void* effects,
    uint32_t effects_count,
    const void* particles,
    uint32_t particles_count,
    const void* backdrops,
    uint32_t backdrops_count,
    const SofuuDrawCmd* cmds,
    uint32_t cmds_count
) {
    if (!winPtr) return;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    SofuuStripController* ctl = (SofuuStripController*)g_stripController;
    if (!ctl || !ctl.panelView || ctl.panelView.hidden || win.delegate.closed) return;
    @autoreleasepool {
        CAMetalLayer* layer = (CAMetalLayer*)ctl.panelView.layer;
        if (!layer) return;
        if (layer.device != win.device) {
            layer.device = win.device;
            layer.pixelFormat = win.metalLayer.pixelFormat;
            layer.framebufferOnly = NO;
            layer.presentsWithTransaction = NO;
            layer.opaque = NO;
        }
        CGFloat scale = ctl.panelView.window
            ? MAX(1.0, ctl.panelView.window.backingScaleFactor) : 1.0;
        NSSize size = ctl.panelView.bounds.size;
        layer.contentsScale = scale;
        layer.drawableSize = CGSizeMake(MAX(1.0, size.width * scale),
                                        MAX(1.0, size.height * scale));
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) return;
        static BOOL loggedPanel = NO;
        if (!loggedPanel) {
            loggedPanel = YES;
            NSLog(@"[sofuu-gpu] design panel %.0fx%.0f (%u cmds)",
                  size.width, size.height, cmds_count);
        }
        render_drawlist(
            win, drawable.texture, drawable, 0, nil, uniforms,
            clips, clips_count, quads, quads_count,
            ribbons, ribbons_count, strokes, strokes_count,
            glyphs, glyphs_count, icons, icons_count, effects, effects_count,
            particles, particles_count, backdrops, backdrops_count,
            cmds, cmds_count);
    }
}

#endif /* TARGET_OS_OSX */

void* sofuu_macos_create_offscreen(
    const char* msl_source_utf8,
    const uint8_t* msl_lib_bytes,
    size_t msl_lib_len,
    const uint8_t* atlas_pixels,
    uint32_t atlas_w,
    uint32_t atlas_h,
    const uint8_t* icon_pixels,
    uint32_t icon_w,
    uint32_t icon_h
) {
    @autoreleasepool {
        SofuuMacWindow* r = create_renderer(
            msl_source_utf8, msl_lib_bytes, msl_lib_len,
            atlas_pixels, atlas_w, atlas_h,
            icon_pixels, icon_w, icon_h);
        if (!r) return NULL;
        return (__bridge_retained void*)r;
    }
}

int sofuu_macos_render_offscreen(
    void* ptr,
    uint32_t width,
    uint32_t height,
    const SofuuFrameUniforms* uniforms,
    const void* clips,
    uint32_t clips_count,
    const void* quads,
    uint32_t quads_count,
    const void* ribbons,
    uint32_t ribbons_count,
    const void* strokes,
    uint32_t strokes_count,
    const void* glyphs,
    uint32_t glyphs_count,
    const void* icons,
    uint32_t icons_count,
    const void* effects,
    uint32_t effects_count,
    const void* particles,
    uint32_t particles_count,
    const void* backdrops,
    uint32_t backdrops_count,
    const SofuuDrawCmd* cmds,
    uint32_t cmds_count,
    uint8_t* out_rgba,
    size_t out_len
) {
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)ptr;
    if (!win || !out_rgba) return -1;
    if (width == 0 || height == 0) return -2;
    size_t need = (size_t)width * (size_t)height * 4;
    if (out_len < need) return -3;
    @autoreleasepool {
        MTLTextureDescriptor* desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                         width:width
                                        height:height
                                     mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> target = [win.device newTextureWithDescriptor:desc];
        if (!target) return -4;
        id<MTLBuffer> readback = [win.device newBufferWithLength:need
                                                        options:MTLResourceStorageModeShared];
        if (!readback) return -5;
        int rc = render_drawlist(
            win, target, nil, 1, readback, uniforms,
            clips, clips_count, quads, quads_count,
            ribbons, ribbons_count, strokes, strokes_count,
            glyphs, glyphs_count, icons, icons_count, effects, effects_count,
            particles, particles_count, backdrops, backdrops_count,
            cmds, cmds_count);
        if (rc != 0) return -6;
        memcpy(out_rgba, readback.contents, need);
        for (size_t i = 0; i + 3 < need; i += 4) {
            uint8_t b = out_rgba[i];
            out_rgba[i] = out_rgba[i + 2];
            out_rgba[i + 2] = b;
        }
        return 0;
    }
}

#if TARGET_OS_OSX

int sofuu_macos_window_focused(void* winPtr) {
    if (!winPtr) return 1;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    return (win.window && win.window.isKeyWindow) ? 1 : 0;
}

int sofuu_macos_reduce_motion(void) {
    if (@available(macOS 10.12, *)) {
        return NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion ? 1 : 0;
    }
    return 0;
}

int sofuu_macos_poll_or_wait(void* winPtr, int wait_forever, double timeout_sec) {
    if (!winPtr) return 0;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    if (win.delegate.closed) return 0;
    @autoreleasepool {
        NSDate* limit = wait_forever
            ? [NSDate distantFuture]
            : [NSDate dateWithTimeIntervalSinceNow:MAX(0.0, timeout_sec)];

        NSEvent* ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                         untilDate:limit
                                            inMode:NSDefaultRunLoopMode
                                           dequeue:YES];
        if (ev) {
            if (ev.type != NSEventTypeApplicationDefined) {
                [NSApp sendEvent:ev];
            }
            // Drain all already-queued events in the same batch for minimum input latency.
            while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                            untilDate:nil
                                               inMode:NSDefaultRunLoopMode
                                              dequeue:YES])) {
                if (ev.type != NSEventTypeApplicationDefined) {
                    [NSApp sendEvent:ev];
                }
            }
        }
        [NSApp updateWindows];
        return win.delegate.closed ? 0 : 1;
    }
}

void sofuu_macos_strip_set_collapsed(int collapsed) {
    if (!g_stripController) return;
    [(id)g_stripController applyCollapsed:collapsed ? YES : NO];
}

void sofuu_macos_window_activate(void* winPtr) {
    if (!winPtr) return;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)winPtr;
    @autoreleasepool {
        if (win.window) [win.window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
    }
}

void sofuu_macos_strip_set_design(const char* json_utf8) {
    if (!g_stripController || !json_utf8) return;
    NSString* json = [NSString stringWithUTF8String:json_utf8];
    [(id)g_stripController setDesignJSON:json];
}

#endif /* TARGET_OS_OSX */

/* ── Mode B: host-owned MTLDevice + CAMetalLayer ─────────────────────
 *
 * A host that already owns its layer (a plugin host view, an iOS
 * CAMetalLayer, a snapshot harness) can drive the same Metal compositor
 * without sofuu-gpu creating an NSWindow or an AppKit run loop. The
 * returned handle is opaque; the device and layer stay owned by the host.
 * We retain the layer while attached so the host cannot free it under us.
 * sofuu_macos_surface_render is the only entry that calls nextDrawable and
 * presents; the host controls its own display link / pacing.
 */
void* sofuu_macos_surface_create(
    void* mtl_device,
    void* ca_metal_layer,
    const char* msl_source_utf8,
    const uint8_t* msl_lib_bytes,
    size_t msl_lib_len,
    const uint8_t* atlas_pixels,
    uint32_t atlas_w,
    uint32_t atlas_h,
    const uint8_t* icon_pixels,
    uint32_t icon_w,
    uint32_t icon_h
) {
    if (!mtl_device || !ca_metal_layer || !msl_source_utf8) return NULL;
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
        CAMetalLayer* layer = (__bridge CAMetalLayer*)ca_metal_layer;
        if (![layer isKindOfClass:[CAMetalLayer class]]) return NULL;
        SofuuMacWindow* r = create_renderer_on_device(
            device, msl_source_utf8, msl_lib_bytes, msl_lib_len,
            atlas_pixels, atlas_w, atlas_h, icon_pixels, icon_w, icon_h);
        if (!r) return NULL;
        r.metalLayer = layer;
        return (__bridge_retained void*)r;
    }
}

void sofuu_macos_surface_destroy(void* surface) {
    if (!surface) return;
    @autoreleasepool {
        SofuuMacWindow* r = (__bridge_transfer SofuuMacWindow*)surface;
        r.metalLayer = nil;
    }
}

int sofuu_macos_surface_render(
    void* surface,
    const SofuuFrameUniforms* uniforms,
    const void* clips,
    uint32_t clips_count,
    const void* quads,
    uint32_t quads_count,
    const void* ribbons,
    uint32_t ribbons_count,
    const void* strokes,
    uint32_t strokes_count,
    const void* glyphs,
    uint32_t glyphs_count,
    const void* icons,
    uint32_t icons_count,
    const void* effects,
    uint32_t effects_count,
    const void* particles,
    uint32_t particles_count,
    const void* backdrops,
    uint32_t backdrops_count,
    const SofuuDrawCmd* cmds,
    uint32_t cmds_count
) {
    if (!surface || !uniforms) return -1;
    SofuuMacWindow* win = (__bridge SofuuMacWindow*)surface;
    if (!win.metalLayer) return -2;
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [win.metalLayer nextDrawable];
        if (!drawable) return -3;
        int rc = render_drawlist(
            win, drawable.texture, drawable, 0, nil, uniforms,
            clips, clips_count, quads, quads_count,
            ribbons, ribbons_count, strokes, strokes_count,
            glyphs, glyphs_count, icons, icons_count, effects, effects_count,
            particles, particles_count, backdrops, backdrops_count,
            cmds, cmds_count);
        return rc == 0 ? 0 : -6;
    }
}
