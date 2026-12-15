// Compile with stats_hud.m and -fobjc-arc -framework AppKit -framework QuartzCore.
#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>
#import <assert.h>

extern void *bm_stats_attach(NSWindow *window);
extern void bm_stats_update(void *hud, double fps);
extern void bm_stats_set_minimal(void *hud, int minimal);
extern void bm_stats_set_position(void *hud, int position);

int main(void) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        NSUserDefaults *defaults = NSUserDefaults.standardUserDefaults;
        [defaults removeObjectForKey:@"StatsHUDCompact"];
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 800, 600)
            styleMask:NSWindowStyleMaskBorderless backing:NSBackingStoreBuffered defer:NO];
        NSView *content = window.contentView;
        content.layer = [CAMetalLayer layer];
        content.wantsLayer = YES;
        NSView *hud = (__bridge NSView *)bm_stats_attach(window);
        NSButton *corner = hud.subviews.firstObject;
        NSArray *expected = @[@"— FPS", @"4.7 FPS", @"0.0 FPS"];
        for (NSUInteger i = 0; i < 3; ++i) {
            bm_stats_update((__bridge void *)hud, i == 0 ? -1 : i == 1 ? 4.73 : 0);
            NSAttributedString *frames = [hud valueForKey:@"frames"];
            assert([corner.accessibilityLabel isEqualToString:i == 1 ? @"Expand statistics" : @"Collapse statistics"]);
            NSAttributedString *ram = [hud valueForKey:@"ram"];
            assert([ram.string hasSuffix:@" GB"]);
            assert([frames.string isEqualToString:expected[i]]);
            bm_stats_update((__bridge void *)hud, i == 0 ? -1 : i == 1 ? 4.74 : 0);
            assert(frames == [hud valueForKey:@"frames"]);
            [content layoutSubtreeIfNeeded];
            assert(NSMinX(hud.frame) == 10 && NSMaxY(hud.frame) == NSHeight(content.bounds)-10);
            assert((NSHeight(hud.frame) < 50) == (i == 1));
            NSPoint buttonPoint = [corner convertPoint:NSMakePoint(25, 25) toView:content];
            assert([hud hitTest:buttonPoint] == corner);
            assert([hud hitTest:[hud convertPoint:NSMakePoint(5, 5) toView:content]] == nil);
            NSBitmapImageRep *bitmap = [hud bitmapImageRepForCachingDisplayInRect:hud.bounds];
            [hud cacheDisplayInRect:hud.bounds toBitmapImageRep:bitmap];
            assert(bitmap.pixelsWide > 0);
            [corner performClick:nil];
            [window setContentSize:NSMakeSize(640, 480)];
        }

        // The loop leaves the standard HUD in compact mode.
        bm_stats_set_minimal((__bridge void *)hud, 1);
        bm_stats_update((__bridge void *)hud, 29.75);
        [content layoutSubtreeIfNeeded];
        assert(corner.hidden && NSHeight(hud.frame) == 22);
        assert([hud hitTest:[hud convertPoint:NSMakePoint(5, 5) toView:content]] == nil);
        assert([[(NSAttributedString *)[hud valueForKey:@"frames"] string] isEqualToString:@"29.8 FPS"]);
        assert(![[(NSAttributedString *)[hud valueForKey:@"ram"] string] containsString:@"/"]);

        NSBitmapImageRep *minimal = [[NSBitmapImageRep alloc]
            initWithBitmapDataPlanes:NULL pixelsWide:ceil(NSWidth(hud.bounds)) pixelsHigh:22
            bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSCalibratedRGBColorSpace
            bytesPerRow:0 bitsPerPixel:0];
        [NSGraphicsContext saveGraphicsState];
        NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithBitmapImageRep:minimal];
        [NSColor.clearColor setFill];
        NSRectFillUsingOperation(hud.bounds, NSCompositingOperationCopy);
        [hud drawRect:hud.bounds];
        [NSGraphicsContext restoreGraphicsState];
        assert([minimal colorAtX:0 y:0].alphaComponent == 0);

        bm_stats_set_minimal((__bridge void *)hud, 0);
        [content layoutSubtreeIfNeeded];
        assert(!corner.hidden && NSHeight(hud.frame) == 46);
        assert([corner.accessibilityLabel isEqualToString:@"Expand statistics"]);

        for (int position = 0; position < 4; ++position) {
            bm_stats_set_position((__bridge void *)hud, position);
            [window setContentSize:NSMakeSize(680 + 25 * position, 480 + 25 * position)];
            for (int minimal = 0; minimal <= 1; ++minimal) {
                bm_stats_set_minimal((__bridge void *)hud, minimal);
                [content layoutSubtreeIfNeeded];
                if (position % 2) {
                    assert(NSMaxX(hud.frame) == NSWidth(content.bounds) - 10);
                } else {
                    assert(NSMinX(hud.frame) == 10);
                }
                if (position >= 2) {
                    assert(NSMinY(hud.frame) == 10);
                } else {
                    assert(NSMaxY(hud.frame) == NSHeight(content.bounds) - 10);
                }
            }
        }

        // A new HUD restores the standard size even if the previous HUD was minimal.
        [hud removeFromSuperview];
        hud = (__bridge NSView *)bm_stats_attach(window);
        [content layoutSubtreeIfNeeded];
        assert(NSHeight(hud.frame) == 46);
        corner = hud.subviews.firstObject;
        [corner performClick:nil];
        [hud removeFromSuperview];
        hud = (__bridge NSView *)bm_stats_attach(window);
        [content layoutSubtreeIfNeeded];
        assert(NSHeight(hud.frame) == 102);
        [defaults removeObjectForKey:@"StatsHUDCompact"];
    }
    return 0;
}
