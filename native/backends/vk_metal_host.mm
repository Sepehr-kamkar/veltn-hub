/*
 * Veltn-Core v1.1.0 — Apple Metal Objective-C++ Zero-Copy Host Bridge (Apple Silicon Unified Memory)
 * Compiles on macOS with:
 *   clang++ -O3 -std=c++17 -fobjc-arc -shared -framework Metal -framework Foundation \
 *           native/backends/vk_metal_host.mm -o libveltn_vk_metal.dylib
 */

#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

extern "C" {

int vk_metal_device_count(void) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
        return devs ? (int)[devs count] : 0;
    }
}

int vk_metal_device_name(char *buf, int buf_len) {
    if (!buf || buf_len <= 1) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -2;
        const char *utf8 = [[dev name] UTF8String];
        if (!utf8) return -3;
        snprintf(buf, (size_t)buf_len, "%s", utf8);
        return 0;
    }
}

} /* extern "C" */
#endif
