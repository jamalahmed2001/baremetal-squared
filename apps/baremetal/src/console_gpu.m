#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

// Read the accelerator for the Metal device this process will use.
uint32_t bm_console_gpu(char *name, size_t capacity) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 0;

        if (![device.name getCString:name maxLength:capacity encoding:NSUTF8StringEncoding]) {
            name[0] = '\0';
        }
        if (![device.name hasPrefix:@"Apple "] || !device.registryID) return 0;

        io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault,
            IORegistryEntryIDMatching(device.registryID));
        if (!service) return 0;
        id count = CFBridgingRelease(IORegistryEntryCreateCFProperty(service,
            CFSTR("gpu-core-count"), kCFAllocatorDefault, 0));
        IOObjectRelease(service);
        return [count isKindOfClass:NSNumber.class] && [count intValue] > 0
            ? [count unsignedIntValue] : 0;
    }
}
