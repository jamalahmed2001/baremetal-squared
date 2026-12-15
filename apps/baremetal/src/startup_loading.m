// AppKit startup indicator, owned by the game's content view.
#import <AppKit/AppKit.h>

void *bm_startup_loading_attach(NSWindow *window) {
    NSProgressIndicator *spinner = [NSProgressIndicator new];
    spinner.style = NSProgressIndicatorStyleSpinning;
    spinner.indeterminate = YES;
    spinner.controlSize = NSControlSizeRegular;
    spinner.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    [spinner.widthAnchor constraintEqualToConstant:24].active = YES;
    [spinner.heightAnchor constraintEqualToConstant:24].active = YES;

    NSTextField *title = [NSTextField labelWithString:@"Starting game…"];
    title.font = [NSFont systemFontOfSize:16 weight:NSFontWeightMedium];
    title.textColor = NSColor.whiteColor;
    NSStackView *indicator = [NSStackView stackViewWithViews:@[spinner, title]];
    indicator.orientation = NSUserInterfaceLayoutOrientationVertical;
    indicator.alignment = NSLayoutAttributeCenterX;
    indicator.spacing = 12;
    indicator.translatesAutoresizingMaskIntoConstraints = NO;

    NSView *content = window.contentView;
    [content addSubview:indicator];
    [NSLayoutConstraint activateConstraints:@[
        [indicator.centerXAnchor constraintEqualToAnchor:content.centerXAnchor],
        [indicator.centerYAnchor constraintEqualToAnchor:content.centerYAnchor],
    ]];
    [spinner startAnimation:nil];
    return (__bridge void *)indicator;
}

void bm_startup_loading_set_hidden(void *view, int hidden) {
    NSStackView *indicator = (__bridge NSStackView *)view;
    BOOL hide = hidden != 0;
    if (indicator.hidden == hide) return;
    NSProgressIndicator *spinner = indicator.arrangedSubviews.firstObject;
    indicator.hidden = hide;
    if (hide) [spinner stopAnimation:nil];
    else [spinner startAnimation:nil];
}
