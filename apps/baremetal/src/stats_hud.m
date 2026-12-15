// AppKit overlays. The window updates them on its main thread.
#import <AppKit/AppKit.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <mach/mach.h>
#import <stdlib.h>
#import <sys/resource.h>
#import <sys/sysctl.h>

static NSString *const HUDCompactPreference = @"StatsHUDCompact";

void bm_prewarm_colors(NSAppearance *appearance, CALayer *track, CALayer *fill, CATextLayer *text) {
    [appearance performAsCurrentDrawingAppearance:^{
        CGColorRef foreground = NSColor.labelColor.CGColor;
        text.foregroundColor = foreground;
        fill.backgroundColor = foreground;
        track.backgroundColor = NSColor.separatorColor.CGColor;
    }];
}

static NSString *hardware(const char *key) {
    char value[256] = {0};
    size_t length = sizeof(value);
    if (sysctlbyname(key, value, &length, NULL, 0) || !length) return @"—";
    return [NSString stringWithUTF8String:value] ?: @"—";
}

static NSString *architecture(void) {
    return @"arm64";
}

static double cpuSeconds(void) {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage)) return NAN;
    return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
        (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) * 1e-6;
}

static double footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS ||
        count < TASK_VM_INFO_REV1_COUNT) return NAN;
    return info.phys_footprint / 1e9;
}

// Keep this layout in sync with HostStats in window.rs.
typedef struct {
    double footprintGB, gpuMemoryGB, cpuPercent, gpuPercent;
} BMHostStats;

static io_service_t gpuService;

static void releaseGPUService(void) {
    if (gpuService) {
        IOObjectRelease(gpuService);
        gpuService = IO_OBJECT_NULL;
    }
}

static double gpuUtilization(id<MTLDevice> device) {
    // Only the AppKit thread samples this cache, for the lifetime of the windowed run.
    static uint64_t cachedRegistryID;
    uint64_t registryID = device.registryID;
    if (!registryID) return NAN;
    if (registryID != cachedRegistryID) {
        if (!cachedRegistryID) atexit(releaseGPUService);
        releaseGPUService();
        gpuService = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(registryID));
        cachedRegistryID = registryID;
    }
    if (!gpuService) return NAN;
    id stats = CFBridgingRelease(IORegistryEntryCreateCFProperty(gpuService, CFSTR("PerformanceStatistics"),
                                                               kCFAllocatorDefault, 0));
    if (![stats isKindOfClass:NSDictionary.class]) return NAN;
    // The Apple GPU driver exposes device-wide utilization when this counter is available.
    id value = stats[@"Device Utilization %"];
    return [value isKindOfClass:NSNumber.class] ? [value doubleValue] : NAN;
}

void bm_stats_sample_host(CAMetalLayer *layer, BMHostStats *stats) {
    // One window, sampled on the AppKit thread by both the title bar and the HUD.
    static double previousTime, previousCPU;
    NSProcessInfo *process = NSProcessInfo.processInfo;
    double now = process.systemUptime;
    double cpu = cpuSeconds();
    double capacity = (now - previousTime) * process.activeProcessorCount;
    id<MTLDevice> device = layer.device;
    *stats = (BMHostStats){
        .footprintGB = footprint(),
        .gpuMemoryGB = device ? device.currentAllocatedSize / 1e9 : NAN,
        .cpuPercent = previousTime > 0 && capacity > 0 ? 100 * (cpu - previousCPU) / capacity : NAN,
        .gpuPercent = gpuUtilization(device),
    };
    previousTime = now;
    previousCPU = cpu;
}

static NSColor *rgb(unsigned hex, CGFloat alpha) {
    return [NSColor colorWithSRGBRed:(hex >> 16) / 255.0 green:((hex >> 8) & 255) / 255.0
                                blue:(hex & 255) / 255.0 alpha:alpha];
}

static NSAttributedString *label(NSString *text, CGFloat size, NSColor *color, BOOL bold) {
    NSFont *font = [NSFont monospacedDigitSystemFontOfSize:size
                           weight:bold ? NSFontWeightSemibold : NSFontWeightRegular];
    return [[NSAttributedString alloc] initWithString:text attributes:@{
        NSFontAttributeName:font, NSForegroundColorAttributeName:color
    }];
}

static NSString *number(double value, int precision) {
    if (!isfinite(value)) return @"—";
    return [NSString stringWithFormat:@"%.*f", precision, value];
}

@interface BMCornerButton : NSButton
@end
@implementation BMCornerButton
- (BOOL)acceptsFirstResponder { return NO; }
- (BOOL)isFlipped { return YES; }
- (void)drawRect:(NSRect)dirty {
    CGFloat w = NSWidth(self.bounds), h = NSHeight(self.bounds);
    NSBezierPath *corner = [NSBezierPath bezierPath];
    [corner moveToPoint:NSMakePoint(w, h-20)];
    [corner lineToPoint:NSMakePoint(w, h)];
    [corner lineToPoint:NSMakePoint(w-20, h)];
    [corner closePath];
    [rgb(0xf6c2bb, 1) setFill];
    [corner fill];
    NSBezierPath *arrow = [NSBezierPath bezierPath];
    [arrow moveToPoint:NSMakePoint(w-5, h-11)];
    [arrow lineToPoint:NSMakePoint(w-5, h-5)];
    [arrow lineToPoint:NSMakePoint(w-11, h-5)];
    [rgb(0x44374e, 1) setStroke];
    arrow.lineWidth = 1.5;
    [arrow stroke];
}
@end

typedef enum {
    BMHUDTopLeft, BMHUDTopRight, BMHUDBottomLeft, BMHUDBottomRight
} BMHUDPosition;

@interface BMStatsHUD : NSView {
    BMCornerButton *_corner;
    NSAttributedString *_machine, *_runtime;
    NSGradient *_accent;
    NSAttributedString *_frames, *_cpu, *_ram, *_cpuLabel, *_ramLabel;
    NSArray<NSLayoutConstraint *> *_positionConstraints;
    BMHUDPosition _position;
    double _fps, _load, _used, _total;
    BOOL _compact, _minimal;
}
- (void)sample:(double)fps host:(const BMHostStats *)host;
- (void)setMinimal:(BOOL)minimal;
- (void)setPosition:(BMHUDPosition)position;
@end

@implementation BMStatsHUD
- (BOOL)isFlipped { return YES; }
- (NSView *)hitTest:(NSPoint)point {
    if (_minimal) return nil;
    NSView *hit = [super hitTest:point];
    return hit == _corner ? hit : nil;
}
- (instancetype)initWithFrame:(NSRect)rect {
    if (!(self = [super initWithFrame:rect])) return nil;
    _compact = [NSUserDefaults.standardUserDefaults boolForKey:HUDCompactPreference];
    NSProcessInfo *process = NSProcessInfo.processInfo;
    NSOperatingSystemVersion os = process.operatingSystemVersion;
    NSString *machine = [NSString stringWithFormat:@"%@ · %@ · macOS %ld.%ld.%ld",
        hardware("machdep.cpu.brand_string"), hardware("hw.model"),
        (long)os.majorVersion, (long)os.minorVersion, (long)os.patchVersion];
    _machine = label(machine, 13, NSColor.whiteColor, NO);
    _runtime = label([@"Native host · " stringByAppendingString:architecture()], 13, rgb(0xf0e7f2,1), NO);
    _accent = [[NSGradient alloc] initWithColors:@[rgb(0x77ffe2,1),rgb(0xffa3ae,1),rgb(0xffcc9a,1)]];
    _total = process.physicalMemory / 1e9;
    _load = NAN;
    [self setFrameRate:NAN];
    _used = footprint();
    self.wantsLayer = YES;
    self.layer.cornerRadius = 8;
    self.layer.masksToBounds = YES;
    _corner = [[BMCornerButton alloc] initWithFrame:NSZeroRect];
    _corner.bordered = NO;
    _corner.target = self;
    _corner.action = @selector(toggle:);
    [self addSubview:_corner];
    _cpuLabel = label(@"Game CPU", 13, rgb(0xffe0db, 1), NO);
    _ramLabel = label(@"Game RAM", 13, rgb(0xffe0db, 1), NO);
    [self refresh];
    return self;
}
- (void)toggle:(id)sender {
    _compact = !_compact;
    [NSUserDefaults.standardUserDefaults setBool:_compact forKey:HUDCompactPreference];
    [self refresh];
}
- (void)setMinimal:(BOOL)minimal {
    if (_minimal == minimal) return;
    _minimal = minimal;
    _corner.hidden = minimal;
    [self setFrameRate:_fps];
    [self refresh];
}

- (void)setPosition:(BMHUDPosition)position {
    if (_positionConstraints && _position == position) return;
    if (_positionConstraints) [NSLayoutConstraint deactivateConstraints:_positionConstraints];
    _position = position;
    NSView *content = self.superview;
    BOOL right = position == BMHUDTopRight || position == BMHUDBottomRight;
    BOOL bottom = position == BMHUDBottomLeft || position == BMHUDBottomRight;
    _positionConstraints = @[
        right ? [self.rightAnchor constraintEqualToAnchor:content.rightAnchor constant:-10]
              : [self.leftAnchor constraintEqualToAnchor:content.leftAnchor constant:10],
        bottom ? [self.bottomAnchor constraintEqualToAnchor:content.bottomAnchor constant:-10]
               : [self.topAnchor constraintEqualToAnchor:content.topAnchor constant:10],
    ];
    [NSLayoutConstraint activateConstraints:_positionConstraints];
}

- (void)sample:(double)fps host:(const BMHostStats *)host {
    BOOL framesChanged = [self setFrameRate:fps];
    if (!host) {
        if (framesChanged) self.needsDisplay = YES;
        return;
    }
    _load = host->cpuPercent;
    _used = host->footprintGB;
    [self refresh];
}
- (BOOL)setFrameRate:(double)fps {
    if (fps < 0) fps = NAN;
    _fps = fps;
    NSColor *color = _minimal ? NSColor.whiteColor :
        rgb(fps < 15 ? 0xffada4 : fps < 30 ? 0xffdc92 : 0x93ffe7, 1);
    NSString *digits = number(fps, 1);
    if (_frames && [_frames.string isEqualToString:[digits stringByAppendingString:@" FPS"]] &&
        [[_frames attribute:NSForegroundColorAttributeName atIndex:0 effectiveRange:NULL] isEqual:color]) {
        return NO;
    }
    NSMutableAttributedString *frames = [label(digits, _minimal ? 13 : 24, color, YES) mutableCopy];
    [frames appendAttributedString:label(@" FPS", 13, color, YES)];
    if (frames.size.width != _frames.size.width) [self invalidateIntrinsicContentSize];
    _frames = frames;
    return YES;
}
- (void)refresh {
    double fraction = _used / _total;
    NSColor *cpuColor = rgb(_load >= 90 ? 0xff9c9c : _load >= 75 ? 0xffd295 : 0xaad8ff, 1);
    NSColor *ramColor = rgb(fraction >= .9 ? 0xffacd1 : fraction >= .75 ? 0xffe6a3 : 0xeac2ff, 1);
    _cpu = label([number(_load, 0) stringByAppendingString:@"%"], _compact && !_minimal ? 22 : 13,
                 _minimal ? NSColor.whiteColor : cpuColor, YES);
    NSString *ram = _compact || _minimal ? number(_used, 1) :
        [NSString stringWithFormat:@"%@ / %@", number(_used, 1), number(_total, 1)];
    _ram = label([ram stringByAppendingString:@" GB"], _compact && !_minimal ? 22 : 13,
                 _minimal ? NSColor.whiteColor : ramColor, YES);
    [_corner setAccessibilityLabel:_compact ? @"Expand statistics" : @"Collapse statistics"];
    [self invalidateIntrinsicContentSize];
    self.needsDisplay = YES;
}
- (NSSize)intrinsicContentSize {
    if (_minimal) return NSMakeSize(ceil(_frames.size.width + _cpu.size.width + _ram.size.width) + 32, 22);
    CGFloat width;
    if (_compact) {
        width = _frames.size.width + _cpu.size.width + _ram.size.width + 24;
    } else {
        CGFloat metrics = _frames.size.width + 20 + MAX(_cpuLabel.size.width, _ramLabel.size.width)
            + 10 + MAX(_ram.size.width, _cpu.size.width);
        width = MAX(metrics, _machine.size.width);
    }
    return NSMakeSize(ceil(width) + (_compact ? 42 : 32), _compact ? 46 : 102);
}
- (void)layout {
    [super layout];
    if (_minimal) return;
    _corner.frame = NSMakeRect(NSWidth(self.bounds)-32, NSHeight(self.bounds)-32, 32, 32);
}
- (void)drawRect:(NSRect)dirty {
    if (_minimal) {
        [NSGraphicsContext saveGraphicsState];
        NSShadow *shadow = [NSShadow new];
        shadow.shadowColor = NSColor.blackColor;
        shadow.shadowOffset = NSMakeSize(0, -1);
        shadow.shadowBlurRadius = 2;
        [shadow set];
        [_frames drawAtPoint:NSMakePoint(2, 2)];
        [_cpu drawAtPoint:NSMakePoint(16 + _frames.size.width, 2)];
        [_ram drawAtPoint:NSMakePoint(30 + _frames.size.width + _cpu.size.width, 2)];
        [NSGraphicsContext restoreGraphicsState];
        return;
    }
    [rgb(0x453e53, .86) setFill];
    NSRectFillUsingOperation(self.bounds, NSCompositingOperationSourceOver);
    [_accent drawInRect:NSMakeRect(10, 0, NSWidth(self.bounds)-20, 2) angle:0];
    [_frames drawAtPoint:NSMakePoint(12, 8)];
    CGFloat x = 12 + _frames.size.width + (_compact ? 12 : 20);
    if (_compact) {
        [_cpu drawAtPoint:NSMakePoint(x, 10)];
        [_ram drawAtPoint:NSMakePoint(x + _cpu.size.width + 12, 10)];
        return;
    }
    [_cpuLabel drawAtPoint:NSMakePoint(x, 7)];
    [_ramLabel drawAtPoint:NSMakePoint(x, 25)];
    CGFloat right = NSWidth(self.bounds)-15;
    [_cpu drawAtPoint:NSMakePoint(right-_cpu.size.width, 7)];
    [_ram drawAtPoint:NSMakePoint(right-_ram.size.width, 25)];
    [rgb(0xae95a5, .7) setFill];
    NSRectFill(NSMakeRect(12, 48, NSWidth(self.bounds)-24, 1));
    [_machine drawAtPoint:NSMakePoint(12, 55)];
    [_runtime drawAtPoint:NSMakePoint(12, 74)];
}
@end

void *bm_stats_attach(NSWindow *window) {
    NSView *content = window.contentView;
    BMStatsHUD *hud = [[BMStatsHUD alloc] initWithFrame:NSZeroRect];
    hud.translatesAutoresizingMaskIntoConstraints = NO;
    [content addSubview:hud];
    [hud setPosition:BMHUDTopLeft];
    return (__bridge void *)hud;
}

void bm_stats_update(void *hud, double fps, const BMHostStats *host) {
    [(__bridge BMStatsHUD *)hud sample:fps host:host];
}

void bm_stats_set_minimal(void *hud, int minimal) {
    [(__bridge BMStatsHUD *)hud setMinimal:minimal != 0];
}

void bm_stats_set_position(void *hud, int position) {
    [(__bridge BMStatsHUD *)hud setPosition:position];
}

@interface BMFrameTimeHUD : NSVisualEffectView
@property(nonatomic, strong) NSTextField *readout;
@end

@implementation BMFrameTimeHUD
- (NSView *)hitTest:(NSPoint)point {
    (void)point;
    return nil;
}
@end

void bm_frame_time_update(BMFrameTimeHUD *overlay, double average, double worst) {
    overlay.readout.stringValue = [NSString stringWithFormat:@"Frame time   %@ ms avg  /  %@ ms worst",
        number(average, 1), number(worst, 1)];
}

void *bm_frame_time_attach(NSWindow *window) {
    NSView *content = window.contentView;
    BMFrameTimeHUD *overlay = [BMFrameTimeHUD new];
    overlay.material = NSVisualEffectMaterialHUDWindow;
    overlay.blendingMode = NSVisualEffectBlendingModeWithinWindow;
    overlay.state = NSVisualEffectStateActive;
    overlay.wantsLayer = YES;
    overlay.layer.cornerRadius = 8;
    overlay.layer.masksToBounds = YES;
    overlay.translatesAutoresizingMaskIntoConstraints = NO;

    NSTextField *readout = [NSTextField labelWithString:@""];
    readout.font = [NSFont monospacedDigitSystemFontOfSize:13 weight:NSFontWeightMedium];
    readout.textColor = NSColor.labelColor;
    readout.translatesAutoresizingMaskIntoConstraints = NO;
    overlay.readout = readout;
    bm_frame_time_update(overlay, NAN, NAN);
    [overlay addSubview:readout];
    [content addSubview:overlay];
    [NSLayoutConstraint activateConstraints:@[
        [overlay.centerXAnchor constraintEqualToAnchor:content.centerXAnchor],
        [overlay.topAnchor constraintEqualToAnchor:content.topAnchor constant:12],
        [readout.leadingAnchor constraintEqualToAnchor:overlay.leadingAnchor constant:12],
        [readout.trailingAnchor constraintEqualToAnchor:overlay.trailingAnchor constant:-12],
        [readout.topAnchor constraintEqualToAnchor:overlay.topAnchor constant:8],
        [readout.bottomAnchor constraintEqualToAnchor:overlay.bottomAnchor constant:-8],
    ]];
    return (__bridge void *)overlay;
}
