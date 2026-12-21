#import <AppKit/AppKit.h>
#import <GameController/GameController.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <math.h>
#import <sys/xattr.h>

static const char *roundedIconAttribute = "org.baremetalvi.rounded-icon";

static BOOL seriesXUnavailable(void) {
    NSProcessInfo *process = NSProcessInfo.processInfo;
    return process.physicalMemory < (24ULL << 30) &&
        ![process.environment[@"BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY"] isEqualToString:@"1"];
}

static BOOL isRoundedIcon(NSURL *url) {
    char version = 0;
    return getxattr(url.fileSystemRepresentation, roundedIconAttribute, &version, 1, 0, 0) == 1 &&
        version == '1';
}

static void markRoundedIcon(NSURL *url) {
    const char version = '1';
    setxattr(url.fileSystemRepresentation, roundedIconAttribute, &version, 1, 0, 0);
}

static BOOL runTask(NSString *path, NSArray<NSString *> *arguments, NSError **error) {
    NSTask *task = [NSTask new];
    task.executableURL = [NSURL fileURLWithPath:path];
    task.arguments = arguments;
    if (![task launchAndReturnError:error]) return NO;
    [task waitUntilExit];
    return task.terminationStatus == 0;
}

// Legacy ICNS files are drawn directly by the Dock. Use a rounded square
// inside the canvas so artwork has the same visual footprint at every size.
static CGImageRef renderIcon(CGImageRef source, size_t pixels) {
    CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef context = CGBitmapContextCreate(NULL, pixels, pixels, 8, 0, colorSpace,
                                                 (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    CGColorSpaceRelease(colorSpace);
    if (!context) return NULL;
    CGFloat inset = pixels * (100.0 / 1024.0);
    CGRect artwork = CGRectInset(CGRectMake(0, 0, pixels, pixels), inset, inset);
    CGFloat radius = CGRectGetWidth(artwork) * 0.22;
    CGPathRef mask = CGPathCreateWithRoundedRect(artwork, radius, radius, NULL);
    CGContextAddPath(context, mask);
    CGContextClip(context);
    CGPathRelease(mask);

    CGFloat width = CGImageGetWidth(source);
    CGFloat height = CGImageGetHeight(source);
    CGFloat scale = CGRectGetWidth(artwork) / MIN(width, height);
    width *= scale;
    height *= scale;
    CGContextSetInterpolationQuality(context, kCGInterpolationHigh);
    CGContextDrawImage(context, CGRectMake((pixels - width) / 2, (pixels - height) / 2,
                                           width, height), source);
    CGImageRef image = CGBitmapContextCreateImage(context);
    CGContextRelease(context);
    return image;
}

static BOOL writePNG(CGImageRef source, size_t pixels, NSURL *url) {
    CGImageRef image = renderIcon(source, pixels);
    if (!image) return NO;
    CGImageDestinationRef output = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                                                                   CFSTR("public.png"), 1, NULL);
    BOOL written = NO;
    if (output) {
        CGImageDestinationAddImage(output, image, NULL);
        written = CGImageDestinationFinalize(output);
        CFRelease(output);
    }
    CGImageRelease(image);
    return written;
}

static CGImageRef readIconImage(NSURL *input, BOOL *isICNS) {
    CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)input, NULL);
    if (!source) return NULL;
    NSString *type = (__bridge NSString *)CGImageSourceGetType(source);
    BOOL icns = [type isEqualToString:@"com.apple.icns"];
    if (!icns && ![type isEqualToString:@"public.png"]) {
        CFRelease(source);
        return NULL;
    }
    if (isICNS) *isICNS = icns;
    size_t best = 0;
    NSUInteger largest = 0;
    if (icns) {
        for (size_t index = 0; index < CGImageSourceGetCount(source); index++) {
            NSDictionary *properties = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, index, NULL));
            NSUInteger width = [properties[(__bridge NSString *)kCGImagePropertyPixelWidth] unsignedIntegerValue];
            if (width > largest) {
                best = index;
                largest = width;
            }
        }
    }
    NSDictionary *options = @{
        (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
        (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize: @1024
    };
    CGImageRef thumbnail = CGImageSourceCreateThumbnailAtIndex(source, best,
                                                               (__bridge CFDictionaryRef)options);
    CFRelease(source);
    return thumbnail;
}

static BOOL prepareIcon(NSURL *input, NSURL *output, NSError **error) {
    BOOL icns = NO;
    CGImageRef thumbnail = readIconImage(input, &icns);
    if (!thumbnail) return NO;
    if (icns && isRoundedIcon(input)) {
        CGImageRelease(thumbnail);
        return [NSFileManager.defaultManager copyItemAtURL:input toURL:output error:error];
    }

    NSURL *iconset = [[output URLByDeletingPathExtension] URLByAppendingPathExtension:@"iconset"];
    NSFileManager *files = [NSFileManager defaultManager];
    BOOL written = [files createDirectoryAtURL:iconset withIntermediateDirectories:NO
                                    attributes:nil error:error];
    if (written) {
        for (NSNumber *size in @[@16, @32, @128, @256, @512]) {
            NSUInteger pixels = size.unsignedIntegerValue;
            NSString *name = [NSString stringWithFormat:@"icon_%lux%lu", pixels, pixels];
            if (!writePNG(thumbnail, pixels, [iconset URLByAppendingPathComponent:
                                                  [name stringByAppendingString:@".png"]]) ||
                !writePNG(thumbnail, pixels * 2, [iconset URLByAppendingPathComponent:
                                                      [name stringByAppendingString:@"@2x.png"]])) {
                written = NO;
                break;
            }
        }
        if (written) {
            written = runTask(@"/usr/bin/iconutil", @[@"-c", @"icns", @"-o", output.path,
                                                      iconset.path], error);
            if (written) markRoundedIcon(output);
        }
        [files removeItemAtURL:iconset error:nil];
    }
    CGImageRelease(thumbnail);
    return written;
}

static NSImage *iconPreview(NSURL *url) {
    if (isRoundedIcon(url)) return [[NSImage alloc] initWithContentsOfURL:url];
    CGImageRef source = readIconImage(url, NULL);
    if (!source) return nil;
    CGImageRef rounded = renderIcon(source, 144);
    CGImageRelease(source);
    if (!rounded) return nil;
    NSImage *preview = [[NSImage alloc] initWithCGImage:rounded size:NSZeroSize];
    CGImageRelease(rounded);
    return preview;
}

@interface ControllerButtonIndicator : NSBox
- (instancetype)initWithName:(NSString *)name;
- (void)showInput:(GCControllerButtonInput *)input;
@end

@implementation ControllerButtonIndicator {
    NSTextField *_name;
    BOOL _pressed;
    BOOL _available;
}

- (instancetype)initWithName:(NSString *)name {
    self = [super initWithFrame:NSZeroRect];
    if (self) {
        self.boxType = NSBoxCustom;
        self.titlePosition = NSNoTitle;
        self.cornerRadius = 5;
        self.borderWidth = 1;
        self.contentViewMargins = NSZeroSize;
        _name = [NSTextField labelWithString:name];
        _name.font = [NSFont systemFontOfSize:11 weight:NSFontWeightMedium];
        _name.translatesAutoresizingMaskIntoConstraints = NO;
        _name.accessibilityElement = NO;
        [self.contentView addSubview:_name];
        [NSLayoutConstraint activateConstraints:@[
            [self.heightAnchor constraintEqualToConstant:21],
            [self.widthAnchor constraintEqualToConstant:MAX(26, ceil(_name.intrinsicContentSize.width) + 12)],
            [_name.centerXAnchor constraintEqualToAnchor:self.contentView.centerXAnchor],
            [_name.centerYAnchor constraintEqualToAnchor:self.contentView.centerYAnchor],
            [_name.leadingAnchor constraintGreaterThanOrEqualToAnchor:self.contentView.leadingAnchor constant:6],
        ]];
        self.accessibilityElement = YES;
        self.accessibilityRole = NSAccessibilityStaticTextRole;
        self.accessibilityLabel = name;
        _available = YES;
        [self showInput:nil];
    }
    return self;
}

- (void)showInput:(GCControllerButtonInput *)input {
    BOOL available = input != nil;
    BOOL pressed = input.isPressed;
    if (_available == available && _pressed == pressed) return;
    _available = available;
    _pressed = pressed;
    self.fillColor = pressed ? NSColor.controlAccentColor : NSColor.controlBackgroundColor;
    self.borderColor = pressed ? NSColor.controlAccentColor : NSColor.separatorColor;
    _name.textColor = pressed ? NSColor.alternateSelectedControlTextColor
                              : (available ? NSColor.labelColor : NSColor.tertiaryLabelColor);
    self.accessibilityValue = pressed ? @"Pressed" : (available ? @"Released" : @"Unavailable");
}

@end

@interface ControllerStickIndicator : NSView
- (instancetype)initWithName:(NSString *)name;
- (void)showDirection:(GCControllerDirectionPad *)direction;
@end

@implementation ControllerStickIndicator {
    float _x;
    float _y;
}

- (instancetype)initWithName:(NSString *)name {
    self = [super initWithFrame:NSZeroRect];
    if (self) {
        [self.widthAnchor constraintEqualToConstant:40].active = YES;
        [self.heightAnchor constraintEqualToConstant:40].active = YES;
        self.accessibilityElement = YES;
        self.accessibilityRole = NSAccessibilityStaticTextRole;
        self.accessibilityLabel = name;
        self.accessibilityValue = @"Centered";
    }
    return self;
}

- (void)showDirection:(GCControllerDirectionPad *)direction {
    float x = direction.xAxis.value;
    float y = direction.yAxis.value;
    if (_x == x && _y == y) return;
    _x = x;
    _y = y;
    self.accessibilityValue = [NSString stringWithFormat:@"X %+.2f, Y %+.2f", x, y];
    self.needsDisplay = YES;
}

- (void)drawRect:(NSRect)dirtyRect {
    [super drawRect:dirtyRect];
    NSRect circle = NSInsetRect(self.bounds, 1, 1);
    NSPoint center = NSMakePoint(NSMidX(circle), NSMidY(circle));
    NSBezierPath *outline = [NSBezierPath bezierPathWithOvalInRect:circle];
    [NSColor.controlBackgroundColor setFill];
    [outline fill];
    [NSColor.separatorColor setStroke];
    [outline stroke];

    NSBezierPath *axes = [NSBezierPath bezierPath];
    [axes moveToPoint:NSMakePoint(NSMinX(circle) + 5, center.y)];
    [axes lineToPoint:NSMakePoint(NSMaxX(circle) - 5, center.y)];
    [axes moveToPoint:NSMakePoint(center.x, NSMinY(circle) + 5)];
    [axes lineToPoint:NSMakePoint(center.x, NSMaxY(circle) - 5)];
    [axes stroke];

    // Clamp diagonal inputs to the circle so the marker always stays inside.
    CGFloat radius = NSWidth(circle) / 2 - 5;
    CGFloat magnitude = hypot(_x, _y);
    CGFloat scale = radius / MAX(1, magnitude);
    NSRect marker = NSMakeRect(center.x + _x * scale - 3.5, center.y + _y * scale - 3.5, 7, 7);
    [(magnitude > 0.03 ? NSColor.controlAccentColor : NSColor.secondaryLabelColor) setFill];
    [[NSBezierPath bezierPathWithOvalInRect:marker] fill];
}

@end

@interface LauncherSettings : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property(strong) NSWindow *window;
@property(strong) NSImageView *preview;
@property(strong) NSTextField *iconStatus;
@property(strong) NSButton *restoreButton;
@property(strong) NSButton *applyButton;
@property(strong) NSTextField *appNameField;
@property(strong) NSTextField *gameFolder;
@property(strong) NSButton *forgetFolderButton;
@property(strong) NSPopUpButton *consoleMenu;
@property(strong) NSPopUpButton *windowModeMenu;
@property(strong) NSButton *rememberWindowFrameCheckbox;
@property(strong) NSSwitch *hudSwitch;
@property(strong) NSButton *minimalHUDCheckbox;
@property(strong) NSPopUpButton *hudCornerMenu;
@property(strong) NSTextField *logStatus;
@property(strong) NSButton *openLogButton;
@property(strong) NSButton *reportButton;
@property(strong) NSTextField *controllerName;
@property(strong) NSView *controllerMessageRow;
@property(strong) NSTextField *controllerMessage;
@property(copy) NSArray<NSView *> *controllerInputRows;
@property(copy) NSArray<ControllerButtonIndicator *> *controllerButtons;
@property(strong) NSMutableDictionary<NSString *, NSTextField *> *keyboardEquivalents;
@property(strong) ControllerStickIndicator *leftStick;
@property(strong) ControllerStickIndicator *rightStick;
@property(strong) NSLevelIndicator *leftTrigger;
@property(strong) NSLevelIndicator *rightTrigger;
@property(strong) NSTimer *controllerTimer;
@property(copy) NSString *savedIcon;
@property(copy) NSString *script;
@property(copy) NSString *binary;
@property(copy) NSString *version;
@property(copy) NSString *revision;
@property(copy) NSString *revisionLabel;
@property(strong) NSData *pendingIcon;
- (void)showSettings:(id)sender;
@end

@interface SettingsTabs : NSTabViewController
@property(copy) void (^selectionChanged)(NSString *);
@end

@implementation SettingsTabs
- (void)tabView:(NSTabView *)tabView didSelectTabViewItem:(NSTabViewItem *)item {
    [super tabView:tabView didSelectTabViewItem:item];
    if (self.selectionChanged) self.selectionChanged(item.identifier);
}
@end

static NSURL *iconScratchDirectory(void) {
    NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:@"baremetal-icon.XXXXXX"];
    char *temporary = strdup(path.fileSystemRepresentation);
    char *directory = temporary ? mkdtemp(temporary) : NULL;
    NSURL *url = directory ? [NSURL fileURLWithFileSystemRepresentation:directory
                                                            isDirectory:YES relativeToURL:nil] : nil;
    free(temporary);
    return url;
}

static NSTextField *detailLabel(NSString *text) {
    NSTextField *label = [NSTextField wrappingLabelWithString:text];
    label.textColor = NSColor.secondaryLabelColor;
    return label;
}

static NSTextField *sectionTitle(NSString *text) {
    NSTextField *label = [NSTextField labelWithString:text];
    label.font = [NSFont systemFontOfSize:NSFont.systemFontSize weight:NSFontWeightSemibold];
    return label;
}

static NSStackView *verticalStack(NSArray<NSView *> *rows, CGFloat spacing) {
    NSStackView *stack = [NSStackView stackViewWithViews:rows];
    stack.orientation = NSUserInterfaceLayoutOrientationVertical;
    stack.alignment = NSLayoutAttributeLeading;
    stack.spacing = spacing;
    return stack;
}

static NSStackView *controllerPair(NSString *label, NSView *indicator) {
    NSStackView *pair = [NSStackView stackViewWithViews:@[indicator, detailLabel(label)]];
    pair.alignment = NSLayoutAttributeCenterY;
    pair.spacing = 8;
    [pair.widthAnchor constraintEqualToConstant:128].active = YES;
    return pair;
}

static NSLevelIndicator *triggerIndicator(NSString *name) {
    NSLevelIndicator *trigger = [NSLevelIndicator new];
    trigger.levelIndicatorStyle = NSLevelIndicatorStyleContinuousCapacity;
    trigger.minValue = 0;
    trigger.maxValue = 1;
    trigger.warningValue = 1;
    trigger.criticalValue = 1;
    trigger.fillColor = NSColor.controlAccentColor;
    trigger.warningFillColor = NSColor.controlAccentColor;
    trigger.criticalFillColor = NSColor.controlAccentColor;
    trigger.accessibilityLabel = name;
    [trigger.widthAnchor constraintEqualToConstant:83].active = YES;
    return trigger;
}

static NSView *settingsRow(NSString *title, NSView *field) {
    NSView *row = [NSView new];
    NSTextField *label = [NSTextField labelWithString:title];
    label.textColor = NSColor.secondaryLabelColor;
    label.alignment = NSTextAlignmentRight;
    label.translatesAutoresizingMaskIntoConstraints = NO;
    field.translatesAutoresizingMaskIntoConstraints = NO;
    [row addSubview:label];
    [row addSubview:field];
    [NSLayoutConstraint activateConstraints:@[
        [label.leadingAnchor constraintEqualToAnchor:row.leadingAnchor],
        [label.widthAnchor constraintEqualToConstant:112],
        [label.topAnchor constraintEqualToAnchor:row.topAnchor constant:2],
        [label.bottomAnchor constraintLessThanOrEqualToAnchor:row.bottomAnchor],
        [field.leadingAnchor constraintEqualToAnchor:label.trailingAnchor constant:12],
        [field.topAnchor constraintEqualToAnchor:row.topAnchor],
        [field.trailingAnchor constraintLessThanOrEqualToAnchor:row.trailingAnchor],
        [field.bottomAnchor constraintEqualToAnchor:row.bottomAnchor],
    ]];
    return row;
}

static NSBox *settingsSeparator(void) {
    NSBox *separator = [NSBox new];
    separator.boxType = NSBoxSeparator;
    [separator.heightAnchor constraintEqualToConstant:1].active = YES;
    return separator;
}

static NSView *settingsSection(NSArray<NSView *> *rows, NSView *footer) {
    NSView *view = [NSView new];
    NSStackView *stack = verticalStack(rows, 12);
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    [view addSubview:stack];
    [NSLayoutConstraint activateConstraints:@[
        [stack.topAnchor constraintEqualToAnchor:view.topAnchor constant:18],
        [stack.leadingAnchor constraintEqualToAnchor:view.leadingAnchor constant:24],
        [stack.trailingAnchor constraintEqualToAnchor:view.trailingAnchor constant:-24],
    ]];
    for (NSView *row in rows) {
        [row.widthAnchor constraintEqualToAnchor:stack.widthAnchor].active = YES;
    }
    if (footer) {
        NSBox *separator = settingsSeparator();
        separator.translatesAutoresizingMaskIntoConstraints = NO;
        footer.translatesAutoresizingMaskIntoConstraints = NO;
        [view addSubview:separator];
        [view addSubview:footer];
        [NSLayoutConstraint activateConstraints:@[
            [separator.leadingAnchor constraintEqualToAnchor:stack.leadingAnchor],
            [separator.trailingAnchor constraintEqualToAnchor:stack.trailingAnchor],
            [separator.topAnchor constraintGreaterThanOrEqualToAnchor:stack.bottomAnchor constant:14],
            [footer.topAnchor constraintEqualToAnchor:separator.bottomAnchor constant:10],
            [footer.trailingAnchor constraintEqualToAnchor:stack.trailingAnchor],
            [footer.bottomAnchor constraintEqualToAnchor:view.bottomAnchor constant:-12],
        ]];
    } else {
        [stack.bottomAnchor constraintLessThanOrEqualToAnchor:view.bottomAnchor constant:-14].active = YES;
    }
    return view;
}

static const CGFloat settingsWindowWidth = 540;
static const CGFloat settingsTabTopInset = 12;
static const CGFloat settingsPaneHeight = 218;
static const CGFloat iconPaneHeight = 270;
static const CGFloat controllerPaneHeight = 440;
static const CGFloat keyboardOnlyPaneHeight = 330;

static NSTabViewItem *settingsTab(NSString *identifier, NSString *title, NSView *content) {
    NSViewController *controller = [NSViewController new];
    controller.view = content;
    NSTabViewItem *item = [NSTabViewItem tabViewItemWithViewController:controller];
    item.identifier = identifier;
    item.label = title;
    return item;
}

static void openProjectPage(NSString *path) {
    NSString *url = [@"https://github.com/BareMetalVI/BareMetalVI/" stringByAppendingString:path];
    [NSWorkspace.sharedWorkspace openURL:[NSURL URLWithString:url]];
}

static void copyText(NSString *text) {
    NSPasteboard *pasteboard = NSPasteboard.generalPasteboard;
    [pasteboard clearContents];
    [pasteboard setString:text forType:NSPasteboardTypeString];
}

static NSString *logField(NSString *text, NSString *pattern) {
    NSRegularExpression *expression = [NSRegularExpression regularExpressionWithPattern:pattern
                                                         options:NSRegularExpressionAnchorsMatchLines error:nil];
    NSTextCheckingResult *match = [expression firstMatchInString:text options:0
                                                           range:NSMakeRange(0, text.length)];
    return match ? [text substringWithRange:[match rangeAtIndex:1]] : nil;
}

#ifdef BAREMETAL_EMBEDDED_SETTINGS
static LauncherSettings *embeddedSettings;
static __weak NSMenuItem *hudMenuItem;
static __weak NSMenuItem *frameTimeMenuItem;
static __weak NSMenuItem *silentModeMenuItem;
static int runningHUDState = -1;
static int pendingHUDChange = -1;
static int pendingHUDMinimalChange = -1;
static BOOL runningFrameTimeHUD;
static int pendingFrameTimeHUD = -1;
static BOOL runningSilentMode;
static BOOL canChangeSilentMode = YES;
static int pendingSilentMode = -1;
#endif

@implementation LauncherSettings

- (void)displayIcon:(NSImage *)image {
    self.preview.image = image ?: [NSWorkspace.sharedWorkspace iconForContentType:UTTypeApplicationBundle];
    self.iconStatus.stringValue = image ? @"Custom icon" : @"Default icon";
    self.restoreButton.enabled = image != nil;
}

- (void)showError:(NSString *)message details:(NSString *)details {
    NSAlert *alert = [NSAlert new];
    alert.alertStyle = NSAlertStyleWarning;
    alert.messageText = message;
    alert.informativeText = details;
    [alert beginSheetModalForWindow:self.window completionHandler:nil];
}

- (void)chooseIcon:(id)sender {
    (void)sender;
    NSOpenPanel *picker = [NSOpenPanel openPanel];
    picker.title = @"Choose an App Icon";
    picker.prompt = @"Import";
    picker.allowedContentTypes = @[UTTypePNG, [UTType typeWithIdentifier:@"com.apple.icns"]];
    [picker beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse response) {
        if (response != NSModalResponseOK) return;
        NSURL *directory = iconScratchDirectory();
        NSURL *candidate = [directory URLByAppendingPathComponent:@"AppIcon.icns"];
        NSError *error = nil;
        NSData *data = candidate && prepareIcon(picker.URL, candidate, &error)
            ? [NSData dataWithContentsOfURL:candidate options:0 error:&error] : nil;
        if (directory) [[NSFileManager defaultManager] removeItemAtURL:directory error:nil];
        if (!data) {
            [self showError:@"Couldn’t import the icon"
                    details:error.localizedDescription ?: @"Choose a readable PNG or ICNS image."];
            return;
        }
        NSImage *image = [[NSImage alloc] initWithData:data];
        if (!image.isValid) {
            [self showError:@"Couldn’t preview the icon" details:@"Choose a readable PNG or ICNS image."];
            return;
        }
        self.pendingIcon = data;
        [self displayIcon:image];
        self.applyButton.enabled = YES;
    }];
}

- (void)restoreIcon:(id)sender {
    (void)sender;
    self.pendingIcon = nil;
    [self displayIcon:nil];
    self.applyButton.enabled = [[NSFileManager defaultManager] fileExistsAtPath:self.savedIcon];
}

- (void)applySettings:(id)sender {
    (void)sender;
    NSError *error = nil;
    NSURL *directory = self.pendingIcon ? iconScratchDirectory() : nil;
    NSURL *candidate = [directory URLByAppendingPathComponent:@"AppIcon.icns"];
    BOOL prepared = !self.pendingIcon ||
        (candidate && [self.pendingIcon writeToURL:candidate options:NSDataWritingAtomic error:&error]);
    if (prepared && candidate) markRoundedIcon(candidate);
    BOOL applied = prepared && runTask(@"/bin/bash", @[self.script, @"--apply-icon",
                                           candidate.path ?: @"", self.binary], &error);
    if (directory) [[NSFileManager defaultManager] removeItemAtURL:directory error:nil];
    if (!applied) {
        [self showError:@"Couldn’t apply the icon"
                details:error.localizedDescription ?: @"Check that the launcher can write to the app bundle and your Application Support folder."];
        return;
    }
    self.applyButton.enabled = NO;
    self.iconStatus.stringValue = self.pendingIcon ? @"Custom icon saved" : @"Default icon restored";
#ifdef BAREMETAL_EMBEDDED_SETTINGS
    NSApp.applicationIconImage = self.pendingIcon ? [[NSImage alloc] initWithData:self.pendingIcon]
        : [NSWorkspace.sharedWorkspace iconForContentType:UTTypeApplicationBundle];
#endif
}

- (void)applyAppName:(id)sender {
    (void)sender;
    NSString *name = [self.appNameField.stringValue
        stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    NSError *error = nil;
    if (!runTask(@"/bin/bash", @[self.script, @"--apply-name", name, self.binary], &error)) {
        [self showError:@"Couldn’t apply the app name" details:error.localizedDescription];
        return;
    }
    self.appNameField.stringValue = name;
#ifdef BAREMETAL_EMBEDDED_SETTINGS
    NSString *restart = NSProcessInfo.processInfo.environment[@"BAREMETAL_SETTINGS_RESTART_PATH"];
    if (restart.length) {
        if ([@"1" writeToFile:restart atomically:YES encoding:NSUTF8StringEncoding error:&error]) {
            [NSApp terminate:nil];
        } else {
            [self showError:@"Name saved" details:@"Quit and reopen the game to use the new name."];
        }
    }
#endif
}

- (void)restoreAppName:(id)sender {
    self.appNameField.stringValue = @"baremetal";
    [self applyAppName:sender];
}

- (NSView *)iconSettings {
    self.preview = [NSImageView new];
    self.preview.imageScaling = NSImageScaleProportionallyUpOrDown;
    [self.preview setAccessibilityLabel:@"App icon preview"];
    [self.preview.widthAnchor constraintEqualToConstant:72].active = YES;
    [self.preview.heightAnchor constraintEqualToConstant:72].active = YES;
    self.iconStatus = sectionTitle(@"");
    NSButton *choose = [NSButton buttonWithTitle:@"Import Icon…" target:self
                                          action:@selector(chooseIcon:)];
    self.restoreButton = [NSButton buttonWithTitle:@"Restore Default" target:self
                                           action:@selector(restoreIcon:)];
    NSStackView *actions = [NSStackView stackViewWithViews:@[choose, self.restoreButton]];
    actions.spacing = 8;
    NSStackView *iconDetails = verticalStack(@[
        self.iconStatus,
        detailLabel(@"PNG or ICNS, rounded for macOS."),
        actions,
    ], 8);
    NSStackView *iconRow = [NSStackView stackViewWithViews:@[self.preview, iconDetails]];
    iconRow.alignment = NSLayoutAttributeCenterY;
    iconRow.spacing = 16;

    self.applyButton = [NSButton buttonWithTitle:@"Apply Icon" target:self action:@selector(applySettings:)];
    self.applyButton.enabled = NO;
    [self displayIcon:iconPreview([NSURL fileURLWithPath:self.savedIcon])];
    self.restoreButton.enabled = [[NSFileManager defaultManager] fileExistsAtPath:self.savedIcon];
    [iconDetails addArrangedSubview:self.applyButton];
    NSString *savedName = [self readPreference:@"AppName"];
    self.appNameField = [NSTextField textFieldWithString:savedName.length ? savedName : @"baremetal"];
    [self.appNameField setAccessibilityLabel:@"App name"];
    [self.appNameField.widthAnchor constraintEqualToConstant:267].active = YES;
    NSString *applyNameTitle = @"Apply Name";
#ifdef BAREMETAL_EMBEDDED_SETTINGS
    if ([NSProcessInfo.processInfo.environment[@"BAREMETAL_SETTINGS_RESTART_PATH"] length]) {
        applyNameTitle = @"Apply Name and Restart";
    }
#endif
    NSButton *applyName = [NSButton buttonWithTitle:applyNameTitle target:self action:@selector(applyAppName:)];
    NSButton *restoreName = [NSButton buttonWithTitle:@"Restore Default Name" target:self action:@selector(restoreAppName:)];
    NSStackView *nameActions = [NSStackView stackViewWithViews:@[applyName, restoreName]];
    nameActions.spacing = 8;
    return settingsSection(@[
        settingsRow(@"App icon", iconRow),
        settingsSeparator(),
        settingsRow(@"App name", verticalStack(@[self.appNameField, nameActions], 6)),
    ], nil);
}

- (void)refreshHUDPreference {
    BOOL enabled = [[self readPreference:@"StatsHUD"] isEqualToString:@"1"];
#ifdef BAREMETAL_EMBEDDED_SETTINGS
    if (runningHUDState >= 0) enabled = runningHUDState != 0;
#endif
    self.hudSwitch.state = enabled ? NSControlStateValueOn : NSControlStateValueOff;
    self.minimalHUDCheckbox.state = [[self readPreference:@"StatsHUDMinimal"] isEqualToString:@"1"]
        ? NSControlStateValueOn : NSControlStateValueOff;
    NSInteger corner = [self.hudCornerMenu indexOfItemWithRepresentedObject:[self readPreference:@"StatsHUDCorner"]];
    [self.hudCornerMenu selectItemAtIndex:MAX(corner, 0)];
}

- (void)setHUDPreference:(BOOL)enabled {
    if ([self preferencePath:@"StatsHUD"].length &&
        ![self savePreference:@"StatsHUD" value:enabled ? @"1" : @"0"]) {
        [self refreshHUDPreference];
        return;
    }
#ifdef BAREMETAL_EMBEDDED_SETTINGS
    pendingHUDChange = enabled ? 1 : 0;
#endif
}

- (void)changeHUDPreference:(NSSwitch *)sender {
    [self setHUDPreference:sender.state == NSControlStateValueOn];
}

#ifdef BAREMETAL_EMBEDDED_SETTINGS
- (void)toggleStatsHUD:(NSMenuItem *)sender {
    (void)sender;
    int current = pendingHUDChange >= 0 ? pendingHUDChange : runningHUDState;
    [self setHUDPreference:current != 1];
}

- (void)toggleFrameTimeHUD:(NSMenuItem *)sender {
    (void)sender;
    BOOL current = pendingFrameTimeHUD >= 0 ? pendingFrameTimeHUD != 0 : runningFrameTimeHUD;
    if ([self preferencePath:@"FrameTimeHUD"].length &&
        ![self savePreference:@"FrameTimeHUD" value:current ? @"0" : @"1"]) return;
    pendingFrameTimeHUD = !current;
}

- (void)toggleSilentMode:(NSMenuItem *)sender {
    (void)sender;
    if (!canChangeSilentMode) return;
    BOOL current = pendingSilentMode >= 0 ? pendingSilentMode != 0 : runningSilentMode;
    if ([self preferencePath:@"SilentMode"].length &&
        ![self savePreference:@"SilentMode" value:current ? @"0" : @"1"]) return;
    pendingSilentMode = !current;
}

- (BOOL)validateMenuItem:(NSMenuItem *)item {
    return item.action != @selector(toggleSilentMode:) || canChangeSilentMode;
}
#endif

- (void)changeHUDMinimalPreference:(NSButton *)sender {
    BOOL minimal = sender.state == NSControlStateValueOn;
    if (![self savePreference:@"StatsHUDMinimal" value:minimal ? @"1" : @"0"]) {
        [self refreshHUDPreference];
        return;
    }
#ifdef BAREMETAL_EMBEDDED_SETTINGS
    pendingHUDMinimalChange = minimal ? 1 : 0;
#endif
}

- (void)changeHUDCorner:(NSPopUpButton *)sender {
    if (![self savePreference:@"StatsHUDCorner" value:sender.selectedItem.representedObject]) {
        [self refreshHUDPreference];
    }
}

- (NSView *)hudSettings {
    self.hudSwitch = [NSSwitch new];
    self.hudSwitch.target = self;
    self.hudSwitch.action = @selector(changeHUDPreference:);
    self.hudSwitch.accessibilityLabel = @"Show performance overlay";
    self.minimalHUDCheckbox = [NSButton checkboxWithTitle:@"Minimal HUD" target:self
                                                  action:@selector(changeHUDMinimalPreference:)];
    self.hudCornerMenu = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    [self.hudCornerMenu addItemsWithTitles:@[@"Top Left", @"Top Right", @"Bottom Left", @"Bottom Right"]];
    NSArray<NSString *> *corners = @[@"top-left", @"top-right", @"bottom-left", @"bottom-right"];
    [self.hudCornerMenu.itemArray enumerateObjectsUsingBlock:^(NSMenuItem *item, NSUInteger index, BOOL *stop) {
        (void)stop;
        item.representedObject = corners[index];
    }];
    self.hudCornerMenu.target = self;
    self.hudCornerMenu.action = @selector(changeHUDCorner:);
    [self.hudCornerMenu setAccessibilityLabel:@"HUD position"];
    [self refreshHUDPreference];
    return settingsSection(@[
        settingsRow(@"Show overlay", verticalStack(@[
            self.hudSwitch,
            detailLabel(@"Shows FPS, CPU usage, and memory during play."),
        ], 6)),
        settingsSeparator(),
        settingsRow(@"Appearance", verticalStack(@[
            self.minimalHUDCheckbox,
            detailLabel(@"Shows only the values, without a background."),
            detailLabel(@"In the standard HUD, click the corner to switch views."),
        ], 6)),
        settingsSeparator(),
        settingsRow(@"Position", self.hudCornerMenu),
    ], nil);
}

- (NSString *)displayedVersion {
    return self.version.length ? self.version : @"Host not built";
}

- (NSString *)displayedRevision {
    return self.revision.length ? self.revision : @"Unavailable";
}

- (NSString *)systemVersion {
    NSOperatingSystemVersion system = NSProcessInfo.processInfo.operatingSystemVersion;
    return [NSString stringWithFormat:@"%ld.%ld.%ld", system.majorVersion,
            system.minorVersion, system.patchVersion];
}

- (NSString *)versionInfo {
    return [NSString stringWithFormat:@"BareMetalVI %@\n%@: %@\nmacOS %@",
            self.displayedVersion, self.revisionLabel, self.displayedRevision, self.systemVersion];
}

- (void)copyVersionInfo:(id)sender {
    (void)sender;
    copyText(self.versionInfo);
}

- (NSView *)versionSettings {
    NSTextField *revision = [NSTextField labelWithString:self.displayedRevision];
    revision.font = [NSFont monospacedSystemFontOfSize:NSFont.systemFontSize weight:NSFontWeightRegular];
    revision.selectable = YES;
    NSButton *copy = [NSButton buttonWithTitle:@"Copy Version Info" target:self
                                        action:@selector(copyVersionInfo:)];
    return settingsSection(@[
        settingsRow(@"BareMetalVI", [NSTextField labelWithString:self.displayedVersion]),
        settingsRow(self.revisionLabel, revision),
        settingsSeparator(),
        settingsRow(@"macOS", [NSTextField labelWithString:self.systemVersion]),
    ], copy);
}

- (void)openContributors:(id)sender {
    (void)sender;
    openProjectPage(@"graphs/contributors");
}

- (void)openLicense:(id)sender {
    (void)sender;
    openProjectPage(@"blob/dev/LICENSE");
}

- (NSView *)creditsSettings {
    NSButton *contributors = [NSButton buttonWithTitle:@"Contributors on GitHub" target:self
                                                action:@selector(openContributors:)];
    NSButton *license = [NSButton buttonWithTitle:@"GPL-3.0 License" target:self
                                           action:@selector(openLicense:)];
    NSStackView *links = [NSStackView stackViewWithViews:@[contributors, license]];
    links.spacing = 8;
    return settingsSection(@[
        settingsRow(@"BareMetalVI", detailLabel(@"Lakshan Sivakumar and contributors")),
        settingsSeparator(),
        settingsRow(@"Based on", verticalStack(@[
            sectionTitle(@"VIctory and VIctory for macOS"),
            [NSTextField labelWithString:@"Marvisak, Pragyaan Gaur, and contributors"],
        ], 5)),
    ], links);
}

- (NSString *)preferencePath:(NSString *)name {
#ifdef BAREMETAL_EMBEDDED_SETTINGS
    NSString *hudPath = NSProcessInfo.processInfo.environment[@"BAREMETAL_SETTINGS_HUD_PATH"];
    if (hudPath.length) {
        if ([name isEqualToString:@"StatsHUD"]) return hudPath;
        if ([name isEqualToString:@"FrameTimeHUD"] || [name isEqualToString:@"SilentMode"]) {
            return [hudPath.stringByDeletingLastPathComponent stringByAppendingPathComponent:name];
        }
    }
#endif
    return [self.savedIcon.stringByDeletingLastPathComponent stringByAppendingPathComponent:name];
}

- (NSString *)readPreference:(NSString *)name {
    NSString *path = [self preferencePath:name];
    return path.length ? [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil] : nil;
}

- (BOOL)savePreference:(NSString *)name value:(NSString *)value {
    NSString *path = [self preferencePath:name];
    NSError *error = nil;
    if ([[NSFileManager defaultManager] createDirectoryAtPath:path.stringByDeletingLastPathComponent
                                 withIntermediateDirectories:YES attributes:nil error:&error] &&
        [value writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:&error]) {
        return YES;
    }
    [self showError:@"Couldn’t save the setting" details:error.localizedDescription];
    return NO;
}

- (void)refreshLaunchPreferences {
    NSString *path = [self readPreference:@"GamePath"];
    self.gameFolder.stringValue = path.length ? path : @"No game path saved";
    self.gameFolder.toolTip = path;
    self.forgetFolderButton.enabled = path.length > 0;
    NSString *savedConsole = [self readPreference:@"Console"];
    if ([savedConsole isEqualToString:@"series-x"] && seriesXUnavailable()) {
        savedConsole = @"series-s";
    }
    NSInteger console = [self.consoleMenu indexOfItemWithRepresentedObject:savedConsole];
    [self.consoleMenu selectItemAtIndex:MAX(console, 0)];
    NSInteger windowMode = [self.windowModeMenu indexOfItemWithRepresentedObject:[self readPreference:@"WindowMode"]];
    [self.windowModeMenu selectItemAtIndex:MAX(windowMode, 0)];
    self.rememberWindowFrameCheckbox.state = [[self readPreference:@"RememberWindowFrame"] isEqualToString:@"1"]
        ? NSControlStateValueOn : NSControlStateValueOff;
}

- (void)chooseGameFolder:(id)sender {
    (void)sender;
    NSOpenPanel *picker = [NSOpenPanel openPanel];
    picker.title = @"Choose the Game Folder";
    picker.prompt = @"Choose";
    picker.canChooseFiles = NO;
    picker.canChooseDirectories = YES;
    NSString *saved = [self readPreference:@"GamePath"];
    NSFileManager *files = NSFileManager.defaultManager;
    BOOL isDirectory = NO;
    if (saved.length && [files fileExistsAtPath:saved isDirectory:&isDirectory]) {
        picker.directoryURL = [NSURL fileURLWithPath:isDirectory ? saved : saved.stringByDeletingLastPathComponent];
    }
    [picker beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse response) {
        if (response != NSModalResponseOK) return;
        NSString *folder = picker.URL.path;
        for (NSString *entry in [files contentsOfDirectoryAtPath:folder error:nil]) {
            NSString *name = entry.lowercaseString;
            BOOL directory = NO;
            if ([name hasPrefix:@"game_"] && [name hasSuffix:@"master.exe"] &&
                [files fileExistsAtPath:[folder stringByAppendingPathComponent:entry] isDirectory:&directory] &&
                !directory) {
                if ([self savePreference:@"GamePath" value:folder]) [self refreshLaunchPreferences];
                return;
            }
        }
        [self showError:@"Game executable not found"
                details:@"Choose a folder containing a game_*master.exe file."];
    }];
}

- (void)forgetGameFolder:(id)sender {
    (void)sender;
    if ([self savePreference:@"GamePath" value:@""]) [self refreshLaunchPreferences];
}

- (void)changeConsole:(NSPopUpButton *)sender {
    [self savePreference:@"Console" value:sender.selectedItem.representedObject];
    [self refreshLaunchPreferences];
}

- (void)changeWindowMode:(NSPopUpButton *)sender {
    [self savePreference:@"WindowMode" value:sender.selectedItem.representedObject];
    [self refreshLaunchPreferences];
}

- (void)changeRememberWindowFrame:(NSButton *)sender {
    BOOL remember = sender.state == NSControlStateValueOn;
    if (![self savePreference:@"RememberWindowFrame" value:remember ? @"1" : @"0"]) {
        [self refreshLaunchPreferences];
    }
}

- (NSView *)launchSettings {
    self.gameFolder = [NSTextField labelWithString:@""];
    self.gameFolder.lineBreakMode = NSLineBreakByTruncatingMiddle;
    [self.gameFolder.widthAnchor constraintLessThanOrEqualToConstant:448].active = YES;
    [self.gameFolder setAccessibilityLabel:@"Saved game path"];
    NSButton *choose = [NSButton buttonWithTitle:@"Choose Folder…" target:self
                                         action:@selector(chooseGameFolder:)];
    self.forgetFolderButton = [NSButton buttonWithTitle:@"Forget Path" target:self
                                               action:@selector(forgetGameFolder:)];
    NSStackView *folderActions = [NSStackView stackViewWithViews:@[choose, self.forgetFolderButton]];
    folderActions.spacing = 8;
    self.consoleMenu = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    [self.consoleMenu addItemsWithTitles:@[@"Automatic", @"Series S", @"Series X"]];
    NSArray<NSString *> *profiles = @[@"automatic", @"series-s", @"series-x"];
    [self.consoleMenu.itemArray enumerateObjectsUsingBlock:^(NSMenuItem *item, NSUInteger index, BOOL *stop) {
        (void)stop;
        item.representedObject = profiles[index];
    }];
    self.consoleMenu.target = self;
    self.consoleMenu.action = @selector(changeConsole:);
    [self.consoleMenu setAccessibilityLabel:@"Console profile"];
    NSView *consoleField = self.consoleMenu;
    if (seriesXUnavailable()) {
        self.consoleMenu.autoenablesItems = NO;
        [self.consoleMenu itemAtIndex:2].enabled = NO;
        consoleField = verticalStack(@[
            self.consoleMenu, detailLabel(@"Series X needs at least 24 GB of RAM."),
        ], 4);
    }
    self.windowModeMenu = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    [self.windowModeMenu addItemsWithTitles:@[@"Windowed", @"Full Screen"]];
    [self.windowModeMenu itemAtIndex:0].representedObject = @"windowed";
    [self.windowModeMenu itemAtIndex:1].representedObject = @"fullscreen";
    self.windowModeMenu.target = self;
    self.windowModeMenu.action = @selector(changeWindowMode:);
    [self.windowModeMenu setAccessibilityLabel:@"Window mode"];
    self.rememberWindowFrameCheckbox = [NSButton checkboxWithTitle:@"Remember window size and position"
        target:self action:@selector(changeRememberWindowFrame:)];
    [self refreshLaunchPreferences];
    return settingsSection(@[
        settingsRow(@"Game location", verticalStack(@[self.gameFolder, folderActions], 6)),
        settingsSeparator(),
        settingsRow(@"Console profile", consoleField),
        settingsSeparator(),
        settingsRow(@"Open game in", verticalStack(@[
            self.windowModeMenu, self.rememberWindowFrameCheckbox,
        ], 6)),
    ], nil);
}

- (NSURL *)latestLog {
    NSURL *script = [NSURL fileURLWithPath:self.script];
    NSURL *root = script.URLByDeletingLastPathComponent.URLByDeletingLastPathComponent.URLByDeletingLastPathComponent;
    NSURL *runs = [root URLByAppendingPathComponent:@"runs" isDirectory:YES];
    NSArray<NSURL *> *folders = [NSFileManager.defaultManager contentsOfDirectoryAtURL:runs
                                      includingPropertiesForKeys:nil options:NSDirectoryEnumerationSkipsHiddenFiles error:nil];
    NSURL *newest = nil;
    NSDate *newestDate = nil;
    for (NSURL *folder in folders) {
        NSURL *log = [folder URLByAppendingPathComponent:@"baremetal.log"];
        NSDate *modified = nil;
        NSNumber *regular = nil;
        [log getResourceValue:&regular forKey:NSURLIsRegularFileKey error:nil];
        [log getResourceValue:&modified forKey:NSURLContentModificationDateKey error:nil];
        if (regular.boolValue && modified && (!newestDate || [modified compare:newestDate] == NSOrderedDescending)) {
            newest = log;
            newestDate = modified;
        }
    }
    return newest;
}

- (void)refreshDiagnostics {
    NSURL *log = self.latestLog;
    NSDate *date = nil;
    [log getResourceValue:&date forKey:NSURLContentModificationDateKey error:nil];
    self.logStatus.stringValue = date ? [NSDateFormatter localizedStringFromDate:date
                                          dateStyle:NSDateFormatterMediumStyle timeStyle:NSDateFormatterShortStyle]
                                    : @"No session log yet";
    self.openLogButton.enabled = log != nil;
    self.reportButton.enabled = log != nil;
    self.reportButton.title = @"Copy Summary";
}

- (void)openLatestLog:(id)sender {
    (void)sender;
    NSURL *log = self.latestLog;
    if (log && ![NSWorkspace.sharedWorkspace openURL:log]) {
        [self showError:@"Couldn’t open the log" details:@"Check that the session log is still available."];
    }
    [self refreshDiagnostics];
}

- (NSString *)summaryForLog:(NSURL *)log {
    NSFileHandle *file = [NSFileHandle fileHandleForReadingFromURL:log error:nil];
    if (!file) return nil;
    // Copy only known fields from the launcher header and footer. Logs may be
    // large and their free-form content can contain local paths or game data.
    unsigned long long size = 0;
    const NSUInteger sampleSize = 4096;
    NSData *beginning = [file readDataUpToLength:sampleSize error:nil];
    BOOL hasEnd = [file seekToEndReturningOffset:&size error:nil] &&
        [file seekToOffset:(size > sampleSize ? size - sampleSize : 0) error:nil];
    NSData *ending = hasEnd ? [file readDataUpToLength:sampleSize error:nil] : nil;
    [file closeAndReturnError:nil];
    if (!beginning || !ending) return nil;
    NSString *head = [[NSString alloc] initWithData:beginning encoding:NSISOLatin1StringEncoding];
    NSString *tail = [[NSString alloc] initWithData:ending encoding:NSISOLatin1StringEncoding];
    NSString *commit = logField(head, @"^# commit ([a-fA-F0-9]{7,40})$");
    NSString *console = logField(head, @"^# [^\r\n]*, console=(series-[sx])$");
    NSString *status = logField(tail, @"^# exit code (-?[0-9]{1,5})[\r\n]*\\z");
    return [NSString stringWithFormat:
        @"### Environment\n\n%@\n\n### Last launch\n\nSession commit: %@\nConsole: %@\nExit code: %@\n\n### What happened\n\n<Describe what you saw and how to reproduce it.>",
        self.versionInfo, commit ?: @"Unavailable", console ?: @"Unavailable", status ?: @"Not recorded"];
}

- (void)copyDiagnosticSummary:(id)sender {
    (void)sender;
    NSURL *log = self.latestLog;
    NSString *summary = log ? [self summaryForLog:log] : nil;
    [self refreshDiagnostics];
    if (summary) {
        copyText(summary);
        self.reportButton.title = @"Summary Copied";
    } else {
        [self showError:@"Couldn’t read the session log" details:@"Try again after starting a session."];
    }
}

- (NSView *)diagnosticsSettings {
    self.logStatus = detailLabel(@"No session log yet");
    self.openLogButton = [NSButton buttonWithTitle:@"Open Log" target:self action:@selector(openLatestLog:)];
    self.reportButton = [NSButton buttonWithTitle:@"Copy Summary" target:self
                                              action:@selector(copyDiagnosticSummary:)];
    NSStackView *actions = [NSStackView stackViewWithViews:@[self.openLogButton, self.reportButton]];
    actions.spacing = 8;
    [self refreshDiagnostics];
    return settingsSection(@[
        settingsRow(@"Latest session", self.logStatus),
        settingsSeparator(),
        settingsRow(@"Issue summary", detailLabel(@"Includes version, console profile, and exit status.")),
    ], actions);
}

- (void)updateController {
    GCController *controller = GCController.current;
    NSArray<GCController *> *connected = GCController.controllers;
    if (!controller.extendedGamepad) {
        for (GCController *candidate in connected) {
            if (candidate.extendedGamepad) {
                controller = candidate;
                break;
            }
        }
    }
    [self displayController:controller ?: connected.firstObject];
}

- (void)markKeyboardEquivalent:(NSString *)control pressed:(BOOL)pressed {
    self.keyboardEquivalents[control].textColor = pressed ? NSColor.controlAccentColor : NSColor.labelColor;
}

- (void)displayController:(GCController *)controller {
    GCExtendedGamepad *pad = controller.extendedGamepad;
    [self fitSettingsWindowToPaneHeight:pad ? controllerPaneHeight : keyboardOnlyPaneHeight];
    self.controllerName.stringValue = controller ? (controller.vendorName ?: @"Game controller")
                                                : @"No controller connected";
    self.controllerMessageRow.hidden = pad != nil;
    for (NSView *row in self.controllerInputRows) {
        row.hidden = pad == nil;
    }
    if (!pad) {
        self.controllerMessage.stringValue = controller
            ? @"This controller does not provide an extended gamepad profile."
            : @"Pair a gamepad in System Settings or connect it by USB.";
        for (NSTextField *field in self.keyboardEquivalents.allValues) field.textColor = NSColor.labelColor;
        return;
    }

    // Keep this order in sync with the two button rows below.
    GCControllerButtonInput *__unsafe_unretained buttons[] = {
        pad.buttonA, pad.buttonB, pad.buttonX, pad.buttonY, pad.leftShoulder, pad.rightShoulder,
        pad.leftThumbstickButton, pad.rightThumbstickButton, pad.dpad.up, pad.dpad.down,
        pad.dpad.left, pad.dpad.right, pad.buttonMenu, pad.buttonOptions, pad.buttonHome,
    };
    for (NSUInteger index = 0; index < sizeof(buttons) / sizeof(buttons[0]); index++) {
        ControllerButtonIndicator *badge = self.controllerButtons[index];
        [badge showInput:buttons[index]];
        [self markKeyboardEquivalent:badge.accessibilityLabel pressed:buttons[index].isPressed];
    }
    [self.leftStick showDirection:pad.leftThumbstick];
    [self.rightStick showDirection:pad.rightThumbstick];
    self.leftTrigger.doubleValue = pad.leftTrigger.value;
    self.rightTrigger.doubleValue = pad.rightTrigger.value;
    [self markKeyboardEquivalent:@"D-pad" pressed:pad.dpad.up.isPressed || pad.dpad.down.isPressed ||
                                               pad.dpad.left.isPressed || pad.dpad.right.isPressed];
    [self markKeyboardEquivalent:@"Left stick" pressed:hypot(pad.leftThumbstick.xAxis.value,
                                                               pad.leftThumbstick.yAxis.value) > 0.1];
    [self markKeyboardEquivalent:@"Right stick" pressed:hypot(pad.rightThumbstick.xAxis.value,
                                                                pad.rightThumbstick.yAxis.value) > 0.1];
    [self markKeyboardEquivalent:@"LT" pressed:pad.leftTrigger.isPressed];
    [self markKeyboardEquivalent:@"RT" pressed:pad.rightTrigger.isPressed];
}

- (NSView *)keyboardMapping {
    // Keep this reference aligned with fallback() in the GameInput module.
    NSArray<NSArray<NSString *> *> *bindings = @[
        @[@"A (Sprint/OK)", @"Shift / Return", @"B (Crouch/Back)", @"Ctrl / R / Delete"],
        @[@"X (Jump)", @"Space / X", @"Y (Vehicle)", @"F / Y"],
        @[@"LB (Wheel)", @"Tab", @"RB (Cover)", @"Q / E"],
        @[@"LT (Aim/Brake)", @"Right-Click / Z", @"RT (Shoot/Gas)", @"Left-Click / C"],
        @[@"L3 (Horn)", @"G / Option", @"R3 (Look Back)", @"Middle-Click / H"],
        @[@"Menu (Pause)", @"Esc / P", @"View (Camera)", @"V"],
        @[@"Left stick", @"W A S D", @"Right stick", @"Mouse / I J K L"],
        @[@"D-pad", @"Arrow keys", @"Toggle Mouse", @"Click / F12 / Esc"],
    ];
    self.keyboardEquivalents = [NSMutableDictionary dictionary];
    NSMutableArray<NSArray<NSView *> *> *rows = [NSMutableArray array];
    for (NSArray<NSString *> *binding in bindings) {
        NSMutableArray<NSView *> *row = [NSMutableArray arrayWithCapacity:4];
        for (NSUInteger column = 0; column < binding.count; column += 2) {
            NSString *name = binding[column];
            [row addObject:detailLabel(name)];
            NSTextField *keys = [NSTextField labelWithString:binding[column + 1]];
            keys.font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightMedium];
            [row addObject:keys];
            if (name.length) self.keyboardEquivalents[name] = keys;
        }
        [rows addObject:row];
    }
    NSGridView *grid = [NSGridView gridViewWithViews:rows];
    grid.xPlacement = NSGridCellPlacementLeading;
    grid.columnSpacing = 14;
    grid.rowSpacing = 4;
    return verticalStack(@[detailLabel(@"These keys send the equivalent gamepad inputs."),
                           grid], 8);
}

- (NSView *)controllerSettings {
    self.controllerName = sectionTitle(@"No controller connected");
    self.controllerMessage = detailLabel(@"");
    self.controllerMessageRow = settingsRow(@"Connection", self.controllerMessage);

    NSMutableArray<ControllerButtonIndicator *> *badges = [NSMutableArray array];
    NSMutableArray<NSView *> *buttonRows = [NSMutableArray array];
    for (NSArray<NSString *> *names in @[
        @[@"A", @"B", @"X", @"Y", @"LB", @"RB", @"L3", @"R3"],
        @[@"↑", @"↓", @"←", @"→", @"Menu", @"View", @"Home"],
    ]) {
        NSStackView *row = [NSStackView new];
        row.spacing = 5;
        for (NSString *name in names) {
            ControllerButtonIndicator *badge = [[ControllerButtonIndicator alloc] initWithName:name];
            [badges addObject:badge];
            [row addArrangedSubview:badge];
        }
        [buttonRows addObject:row];
    }
    self.controllerButtons = badges;

    self.leftStick = [[ControllerStickIndicator alloc] initWithName:@"Left stick"];
    self.rightStick = [[ControllerStickIndicator alloc] initWithName:@"Right stick"];
    NSStackView *sticks = [NSStackView stackViewWithViews:@[
        controllerPair(@"Left", self.leftStick),
        controllerPair(@"Right", self.rightStick),
    ]];
    sticks.spacing = 12;
    self.leftTrigger = triggerIndicator(@"Left trigger");
    self.rightTrigger = triggerIndicator(@"Right trigger");
    NSStackView *triggers = [NSStackView stackViewWithViews:@[
        controllerPair(@"Left", self.leftTrigger),
        controllerPair(@"Right", self.rightTrigger),
    ]];
    triggers.spacing = 12;
    self.controllerInputRows = @[
        settingsRow(@"Buttons", verticalStack(buttonRows, 5)),
        settingsRow(@"Sticks", sticks),
        settingsRow(@"Triggers", triggers),
    ];
    NSArray *rows = @[
        settingsRow(@"Controller", self.controllerName), settingsSeparator(), self.controllerMessageRow,
    ];
    rows = [rows arrayByAddingObjectsFromArray:self.controllerInputRows];
    rows = [rows arrayByAddingObjectsFromArray:@[
        settingsSeparator(),
        settingsRow(@"Key mapping", self.keyboardMapping),
    ]];
    NSView *content = settingsSection(rows, nil);
    [self displayController:nil];
    return content;
}

- (void)fitSettingsWindowToPaneHeight:(CGFloat)paneHeight {
    if (!self.window) return;
    NSRect current = self.window.frame;
    NSRect frame = [self.window frameRectForContentRect:
        NSMakeRect(0, 0, settingsWindowWidth, paneHeight + settingsTabTopInset)];
    if (NSHeight(frame) == NSHeight(current)) return;
    frame.origin = NSMakePoint(NSMinX(current), NSMaxY(current) - NSHeight(frame));
    NSScreen *screen = self.window.screen;
    if (screen) frame.origin.y = MAX(frame.origin.y, NSMinY(screen.visibleFrame));
    [self.window setFrame:frame display:YES];
}

- (void)settingsTabDidChange:(NSString *)identifier {
    [self.controllerTimer invalidate];
    self.controllerTimer = nil;
    BOOL controller = [identifier isEqualToString:@"controller"];
    if (!controller) {
        [self fitSettingsWindowToPaneHeight:[identifier isEqualToString:@"icon"] ? iconPaneHeight : settingsPaneHeight];
    }
    if ([identifier isEqualToString:@"diagnostics"]) [self refreshDiagnostics];
    if ([identifier isEqualToString:@"launch"]) [self refreshLaunchPreferences];
    if ([identifier isEqualToString:@"hud"]) [self refreshHUDPreference];
    if (!controller) return;
    [self updateController];
    __weak LauncherSettings *weakSelf = self;
    self.controllerTimer = [NSTimer scheduledTimerWithTimeInterval:0.10 repeats:YES
        block:^(NSTimer *timer) {
            (void)timer;
            [weakSelf updateController];
        }];
}

- (void)showSettings:(id)sender {
    (void)sender;
    if (self.window) {
        [self.window makeKeyAndOrderFront:nil];
        return;
    }
    SettingsTabs *tabs = [SettingsTabs new];
    tabs.tabStyle = NSTabViewControllerTabStyleSegmentedControlOnTop;
    tabs.canPropagateSelectedChildViewControllerTitle = NO;
    tabs.tabViewItems = @[
        settingsTab(@"launch", @"Launch", self.launchSettings),
        settingsTab(@"icon", @"Icon", self.iconSettings),
        settingsTab(@"hud", @"HUD", self.hudSettings),
        settingsTab(@"diagnostics", @"Diagnostics", self.diagnosticsSettings),
        settingsTab(@"controller", @"Controller", self.controllerSettings),
        settingsTab(@"version", @"Version", self.versionSettings),
        settingsTab(@"credits", @"Credits", self.creditsSettings),
    ];
    __weak LauncherSettings *weakSelf = self;
    tabs.selectionChanged = ^(NSString *identifier) {
        [weakSelf settingsTabDidChange:identifier];
    };

    NSViewController *container = [NSViewController new];
    container.view = [NSView new];
    [container addChildViewController:tabs];
    NSView *tabContent = tabs.view;
    tabContent.translatesAutoresizingMaskIntoConstraints = NO;
    [container.view addSubview:tabContent];
    [NSLayoutConstraint activateConstraints:@[
        [tabContent.topAnchor constraintEqualToAnchor:container.view.topAnchor constant:settingsTabTopInset],
        [tabContent.leadingAnchor constraintEqualToAnchor:container.view.leadingAnchor],
        [tabContent.trailingAnchor constraintEqualToAnchor:container.view.trailingAnchor],
        [tabContent.bottomAnchor constraintEqualToAnchor:container.view.bottomAnchor],
    ]];

    self.window = [NSWindow windowWithContentViewController:container];
    self.window.title = @"BareMetalVI Settings";
    self.window.styleMask = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable;
    self.window.releasedWhenClosed = NO;
    self.window.collectionBehavior = NSWindowCollectionBehaviorMoveToActiveSpace |
        NSWindowCollectionBehaviorFullScreenAuxiliary;
    self.window.delegate = self;
    [self.window setContentSize:NSMakeSize(settingsWindowWidth, settingsPaneHeight + settingsTabTopInset)];
    [self.window center];
    [self.window makeKeyAndOrderFront:nil];
}

- (void)windowWillClose:(NSNotification *)notification {
    (void)notification;
    [self.controllerTimer invalidate];
    self.controllerTimer = nil;
    self.pendingIcon = nil;
    self.window = nil;
}

static void addSettingsItem(NSMenu *menu, LauncherSettings *settings, NSString *title) {
    NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:title
                                                 action:@selector(showSettings:) keyEquivalent:@","];
    item.target = settings;
    [menu addItem:item];
    [menu addItem:NSMenuItem.separatorItem];
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    (void)notification;
    NSMenu *menuBar = [NSMenu new];
    NSMenuItem *appItem = [NSMenuItem new];
    NSMenu *appMenu = [NSMenu new];
    [menuBar addItem:appItem];
    appItem.submenu = appMenu;
    addSettingsItem(appMenu, self, @"Settings…");
    [appMenu addItemWithTitle:@"Quit BareMetalVI Settings" action:@selector(terminate:)
                keyEquivalent:@"q"];
    NSApp.mainMenu = menuBar;
    [self showSettings:nil];
    [NSApp activate];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)application {
    (void)application;
    return YES;
}

@end

#ifdef BAREMETAL_EMBEDDED_SETTINGS
@interface GameTerminationDelegate : NSObject <NSApplicationDelegate>
@property (nonatomic) void (*shutdown)(void);
@property (nonatomic, weak) NSWindow *gameWindow;
@property (nonatomic) void (*releaseMouse)(NSWindow *);
@end

@implementation GameTerminationDelegate
- (void)applicationWillResignActive:(NSNotification *)notification {
    (void)notification;
    self.releaseMouse(self.gameWindow);
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)application {
    (void)application;
    self.releaseMouse(self.gameWindow);
    self.shutdown();
    return NSTerminateNow;
}
@end

void bm_game_install_termination_delegate(NSWindow *window, void (*shutdown)(void),
                                          void (*releaseMouse)(NSWindow *)) {
    // NSApplication does not retain its delegate.
    static GameTerminationDelegate *delegate;
    delegate = [GameTerminationDelegate new];
    delegate.gameWindow = window;
    delegate.shutdown = shutdown;
    delegate.releaseMouse = releaseMouse;
    NSApp.delegate = delegate;
}

int bm_settings_take_hud_change(void) {
    int change = pendingHUDChange;
    pendingHUDChange = -1;
    return change;
}

int bm_settings_take_hud_minimal_change(void) {
    int change = pendingHUDMinimalChange;
    pendingHUDMinimalChange = -1;
    return change;
}

void bm_settings_set_hud_state(int enabled) {
    runningHUDState = enabled;
    hudMenuItem.state = enabled ? NSControlStateValueOn : NSControlStateValueOff;
    [embeddedSettings refreshHUDPreference];
}

int bm_settings_take_frame_time_change(void) {
    int change = pendingFrameTimeHUD;
    pendingFrameTimeHUD = -1;
    return change;
}

void bm_settings_set_frame_time_state(int enabled) {
    runningFrameTimeHUD = enabled != 0;
    frameTimeMenuItem.state = enabled ? NSControlStateValueOn : NSControlStateValueOff;
}

int bm_settings_take_silent_mode_change(void) {
    int change = pendingSilentMode;
    pendingSilentMode = -1;
    return change;
}

void bm_settings_set_silent_mode_state(int enabled, int canChange) {
    runningSilentMode = enabled != 0;
    canChangeSilentMode = canChange != 0;
    silentModeMenuItem.state = enabled ? NSControlStateValueOn : NSControlStateValueOff;
    silentModeMenuItem.enabled = canChangeSilentMode;
}

static NSMenu *addSubmenu(NSMenu *menu, NSString *title) {
    NSMenu *submenu = [[NSMenu alloc] initWithTitle:title];
    [menu addItemWithTitle:title action:NULL keyEquivalent:@""].submenu = submenu;
    return submenu;
}

void bm_settings_install_menus(NSMenu *menuBar, NSMenu *appMenu, const char *version, const char *revision) {
    NSDictionary<NSString *, NSString *> *environment = NSProcessInfo.processInfo.environment;
    NSString *script = environment[@"BAREMETAL_SETTINGS_SCRIPT"];
    NSString *binary = environment[@"BAREMETAL_SETTINGS_BINARY"];
    NSString *savedIcon = environment[@"BAREMETAL_SETTINGS_ICON_PATH"];
    // NSMenuItem does not retain its target. Keep the controller for both menus.
    embeddedSettings = [LauncherSettings new];
    LauncherSettings *settings = embeddedSettings;
    settings.savedIcon = savedIcon;
    settings.script = script;
    settings.binary = binary;
    settings.version = @(version);
    settings.revision = @(revision);
    settings.revisionLabel = @"Build commit";
    if (script.length && binary.length && savedIcon.length) {
        addSettingsItem(appMenu, settings, @"Settings");
    }
    NSMenuItem *silentItem = [appMenu addItemWithTitle:@"Silent Mode" action:@selector(toggleSilentMode:)
                                         keyEquivalent:@""];
    silentItem.target = settings;
    silentModeMenuItem = silentItem;
    [appMenu addItem:NSMenuItem.separatorItem];

    NSMenu *viewMenu = addSubmenu(menuBar, @"View");
    NSMenuItem *hudItem = [viewMenu addItemWithTitle:@"Show Stats HUD" action:@selector(toggleStatsHUD:)
                                       keyEquivalent:@""];
    hudItem.target = settings;
    hudMenuItem = hudItem;

    NSMenuItem *frameTimeItem = [viewMenu addItemWithTitle:@"Show Frame-Time Overlay"
                                                    action:@selector(toggleFrameTimeHUD:) keyEquivalent:@""];
    frameTimeItem.target = settings;
    frameTimeMenuItem = frameTimeItem;
}
#else
int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc == 4 && strcmp(argv[1], "--convert-icon") == 0) {
            NSURL *input = [NSURL fileURLWithPath:@(argv[2])];
            NSURL *output = [NSURL fileURLWithPath:@(argv[3])];
            return prepareIcon(input, output, NULL) ? 0 : 1;
        }
        if (argc != 6) return 2;
        __attribute__((objc_precise_lifetime)) LauncherSettings *settings = [LauncherSettings new];
        settings.savedIcon = @(argv[1]);
        settings.script = @(argv[2]);
        settings.binary = @(argv[3]);
        settings.version = @(argv[4]);
        settings.revision = @(argv[5]);
        settings.revisionLabel = @"Launcher checkout";
        NSApplication *application = [NSApplication sharedApplication];
        application.delegate = settings;
        [application setActivationPolicy:NSApplicationActivationPolicyRegular];
        [application run];
    }
    return 0;
}
#endif
