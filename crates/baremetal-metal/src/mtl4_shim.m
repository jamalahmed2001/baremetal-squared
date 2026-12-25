// Metal 4 (MTL4) Objective-C shim for BareMetalVI.
// Selectors verified against macOS 26.5 SDK Metal.framework headers:
//   MTL4CommandQueue.h, MTL4CommandBuffer.h, MTL4CommandAllocator.h,
//   MTL4ComputeCommandEncoder.h, MTL4RenderCommandEncoder.h, MTL4RenderPass.h,
//   MTL4ArgumentTable.h, MTL4CommandEncoder.h, MTL4CommitFeedback.h,
//   MTLDevice.h (newMTL4CommandQueue / newCommandBuffer / …).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

#if defined(__MAC_26_0)
#import <MetalFX/MetalFX.h>

bool bm_mtl4_available(void *device) {
    if (device == NULL) {
        return false;
    }
    if (@available(macOS 26.0, *)) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        return [dev respondsToSelector:@selector(newMTL4CommandQueue)];
    }
    return false;
}

void *bm_mtl4_new_command_queue(void *device) {
    if (!bm_mtl4_available(device)) {
        return NULL;
    }
    if (@available(macOS 26.0, *)) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
        return (__bridge_retained void *)q;
    }
    return NULL;
}

void *bm_mtl4_new_command_allocator(void *device) {
    if (!bm_mtl4_available(device)) {
        return NULL;
    }
    if (@available(macOS 26.0, *)) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTL4CommandAllocator> a = [dev newCommandAllocator];
        return (__bridge_retained void *)a;
    }
    return NULL;
}

void *bm_mtl4_new_command_buffer(void *device) {
    if (!bm_mtl4_available(device)) {
        return NULL;
    }
    if (@available(macOS 26.0, *)) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        return (__bridge_retained void *)cb;
    }
    return NULL;
}

void *bm_mtl4_new_argument_table(void *device, uint64_t max_buffers, uint64_t max_textures) {
    if (!bm_mtl4_available(device)) {
        return NULL;
    }
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
            MTL4ArgumentTableDescriptor *desc = [MTL4ArgumentTableDescriptor new];
            desc.maxBufferBindCount = (NSUInteger)max_buffers;
            desc.maxTextureBindCount = (NSUInteger)max_textures;
            desc.initializeBindings = YES;
            NSError *err = nil;
            id<MTL4ArgumentTable> table = [dev newArgumentTableWithDescriptor:desc error:&err];
            (void)err;
            return (__bridge_retained void *)table;
        }
    }
    return NULL;
}

void bm_mtl4_release(void *obj) {
    if (obj != NULL) {
        (void)(__bridge_transfer id)obj;
    }
}

void bm_mtl4_allocator_reset(void *allocator) {
    if (allocator == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandAllocator> a = (__bridge id<MTL4CommandAllocator>)allocator;
        [a reset];
    }
}

void bm_mtl4_queue_add_residency_set(void *mtl4_queue, void *residency_set) {
    if (mtl4_queue == NULL || residency_set == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)mtl4_queue;
        id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)residency_set;
        [q addResidencySet:set];
    }
}

void bm_mtl4_queue_remove_residency_set(void *mtl4_queue, void *residency_set) {
    if (mtl4_queue == NULL || residency_set == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)mtl4_queue;
        id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)residency_set;
        [q removeResidencySet:set];
    }
}

void bm_mtl4_queue_wait_event(void *mtl4_queue, void *event, uint64_t value) {
    if (mtl4_queue == NULL || event == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)mtl4_queue;
        id<MTLEvent> ev = (__bridge id<MTLEvent>)event;
        [q waitForEvent:ev value:value];
    }
}

void bm_mtl4_queue_signal_event(void *mtl4_queue, void *event, uint64_t value) {
    if (mtl4_queue == NULL || event == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)mtl4_queue;
        id<MTLEvent> ev = (__bridge id<MTLEvent>)event;
        [q signalEvent:ev value:value];
    }
}

void bm_mtl4_queue_wait_drawable(void *mtl4_queue, void *drawable) {
    if (mtl4_queue == NULL || drawable == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)mtl4_queue;
        id<MTLDrawable> d = (__bridge id<MTLDrawable>)drawable;
        [q waitForDrawable:d];
    }
}

void bm_mtl4_queue_signal_drawable(void *mtl4_queue, void *drawable) {
    if (mtl4_queue == NULL || drawable == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)mtl4_queue;
        id<MTLDrawable> d = (__bridge id<MTLDrawable>)drawable;
        [q signalDrawable:d];
    }
}

void bm_mtl4_drawable_present(void *drawable) {
    if (drawable == NULL) {
        return;
    }
    id<MTLDrawable> d = (__bridge id<MTLDrawable>)drawable;
    [d present];
}

void bm_mtl4_drawable_present_at_time(void *drawable, double at) {
    if (drawable == NULL) {
        return;
    }
    id<MTLDrawable> d = (__bridge id<MTLDrawable>)drawable;
    [d presentAtTime:(CFTimeInterval)at];
}

void bm_mtl4_cb_begin(void *command_buffer, void *allocator) {
    if (command_buffer == NULL || allocator == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)command_buffer;
        id<MTL4CommandAllocator> a = (__bridge id<MTL4CommandAllocator>)allocator;
        [cb beginCommandBufferWithAllocator:a];
    }
}

void bm_mtl4_cb_end(void *command_buffer) {
    if (command_buffer == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)command_buffer;
        [cb endCommandBuffer];
    }
}

void bm_mtl4_cb_use_residency_set(void *command_buffer, void *residency_set) {
    if (command_buffer == NULL || residency_set == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)command_buffer;
        id<MTLResidencySet> set = (__bridge id<MTLResidencySet>)residency_set;
        [cb useResidencySet:set];
    }
}

void *bm_mtl4_cb_compute_encoder(void *command_buffer) {
    if (command_buffer == NULL) {
        return NULL;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)command_buffer;
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        return (__bridge_retained void *)enc;
    }
    return NULL;
}

void *bm_mtl4_cb_render_encoder(void *command_buffer, void *rpd) {
    if (command_buffer == NULL || rpd == NULL) {
        return NULL;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)command_buffer;
        MTL4RenderPassDescriptor *desc = (__bridge MTL4RenderPassDescriptor *)rpd;
        id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:desc];
        return (__bridge_retained void *)enc;
    }
    return NULL;
}

void bm_mtl4_commit(void *mtl4_queue, void *command_buffer) {
    if (mtl4_queue == NULL || command_buffer == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)mtl4_queue;
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)command_buffer;
        id<MTL4CommandBuffer> bufs[1] = { cb };
        [q commit:bufs count:1];
    }
}

// Commit with a feedback handler that invokes `on_complete(ctx, failed, gpu_start, gpu_end)`
// and CPU-advances `shared_event` to `value` when the workload finishes — success *or* GPU
// error/timeout. Queue-level `signalEvent` alone is skipped when a CB hits
// kIOGPUCommandBufferCallbackErrorTimeout, which wedged the allocator ring and left owed
// queue/title events unsignaled.
typedef void (*bm_mtl4_feedback_fn)(void *ctx, bool failed, double gpu_start, double gpu_end);

void bm_mtl4_commit_batch_with_feedback(
    void *mtl4_queue,
    void *const *command_buffers,
    uint64_t count,
    void *shared_event,
    uint64_t value,
    bm_mtl4_feedback_fn on_complete,
    void *ctx
) {
    if (mtl4_queue == NULL || command_buffers == NULL || count == 0) {
        if (on_complete != NULL) {
            on_complete(ctx, true, 0.0, 0.0);
        }
        return;
    }
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)mtl4_queue;
            __unsafe_unretained id<MTL4CommandBuffer> stack_bufs[16];
            __unsafe_unretained id<MTL4CommandBuffer> *bufs = stack_bufs;
            bool heap_alloc = (count > 16);
            if (heap_alloc) {
                bufs = (__unsafe_unretained id<MTL4CommandBuffer> *)malloc(
                    (size_t)count * sizeof(__unsafe_unretained id<MTL4CommandBuffer>)
                );
                if (bufs == NULL) {
                    if (on_complete != NULL) {
                        on_complete(ctx, true, 0.0, 0.0);
                    }
                    return;
                }
            }
            for (uint64_t i = 0; i < count; i++) {
                if (command_buffers[i] == NULL) {
                    if (heap_alloc) {
                        free(bufs);
                    }
                    if (on_complete != NULL) {
                        on_complete(ctx, true, 0.0, 0.0);
                    }
                    return;
                }
                bufs[i] = (__bridge id<MTL4CommandBuffer>)command_buffers[i];
            }
            id<MTLSharedEvent> ev =
                (shared_event != NULL && value != 0) ? (__bridge id<MTLSharedEvent>)shared_event : nil;
            if (ev == nil && on_complete == NULL) {
                [q commit:(const id<MTL4CommandBuffer> *)bufs count:(NSUInteger)count];
                if (heap_alloc) {
                    free(bufs);
                }
                return;
            }
            // Strong capture: feedback may run after this stack frame returns.
            MTL4CommitOptions *opts = [MTL4CommitOptions new];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                NSError *err = feedback.error;
                bool failed = (err != nil);
                if (failed) {
                    static _Atomic uint32_t err_logs = 0;
                    if (atomic_fetch_add(&err_logs, 1) < 20) {
                        fprintf(
                            stderr,
                            "metal4: command buffer failed: %s (code %ld, domain %s)\n",
                            err.localizedDescription.UTF8String ?: "<no description>",
                            (long)err.code,
                            err.domain.UTF8String ?: "<no domain>"
                        );
                    }
                }
                double gpu_start = (double)feedback.GPUStartTime;
                double gpu_end = (double)feedback.GPUEndTime;
                if (on_complete != NULL) {
                    on_complete(ctx, failed, gpu_start, gpu_end);
                }
                if (ev != nil && ev.signaledValue < value) {
                    ev.signaledValue = value;
                }
            }];
            [q commit:(const id<MTL4CommandBuffer> *)bufs count:(NSUInteger)count options:opts];
            if (heap_alloc) {
                free(bufs);
            }
        }
    } else if (on_complete != NULL) {
        on_complete(ctx, true, 0.0, 0.0);
    }
}

void bm_mtl4_commit_with_feedback(
    void *mtl4_queue,
    void *command_buffer,
    void *shared_event,
    uint64_t value,
    bm_mtl4_feedback_fn on_complete,
    void *ctx
) {
    if (command_buffer == NULL) {
        if (on_complete != NULL) {
            on_complete(ctx, true, 0.0, 0.0);
        }
        return;
    }
    void *bufs[1] = { command_buffer };
    bm_mtl4_commit_batch_with_feedback(mtl4_queue, bufs, 1, shared_event, value, on_complete, ctx);
}

void bm_mtl4_commit_with_completion(
    void *mtl4_queue,
    void *command_buffer,
    void *shared_event,
    uint64_t value
) {
    bm_mtl4_commit_with_feedback(mtl4_queue, command_buffer, shared_event, value, NULL, NULL);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

// Hot encoder, argument-table, barrier, draw, and dispatch wrappers: callers can only obtain
// non-null MTL4 handles after `bm_mtl4_available` and `Mtl4Queue::try_create` succeeded.

void bm_mtl4_enc_end(void *encoder) {
    if (encoder == NULL) {
        return;
    }
    id<MTL4CommandEncoder> e = (__bridge id<MTL4CommandEncoder>)encoder;
    [e endEncoding];
}

void bm_mtl4_enc_set_pipeline(void *encoder, void *pso) {
    if (encoder == NULL || pso == NULL) {
        return;
    }
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pso;
    [e setComputePipelineState:p];
}

void bm_mtl4_enc_set_argument_table(void *encoder, void *table) {
    if (encoder == NULL) {
        return;
    }
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    id<MTL4ArgumentTable> t = table ? (__bridge id<MTL4ArgumentTable>)table : nil;
    [e setArgumentTable:t];
}

void bm_mtl4_enc_dispatch_threadgroups(
    void *encoder,
    uint64_t gx, uint64_t gy, uint64_t gz,
    uint64_t tx, uint64_t ty, uint64_t tz
) {
    if (encoder == NULL) {
        return;
    }
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    MTLSize groups = MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz);
    MTLSize threads = MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz);
    [e dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}

void bm_mtl4_enc_dispatch_threads(
    void *encoder,
    uint64_t gx, uint64_t gy, uint64_t gz,
    uint64_t tx, uint64_t ty, uint64_t tz
) {
    if (encoder == NULL) {
        return;
    }
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    MTLSize grid = MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz);
    MTLSize threads = MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz);
    [e dispatchThreads:grid threadsPerThreadgroup:threads];
}

void bm_mtl4_enc_dispatch_threadgroups_indirect(
    void *encoder,
    uint64_t indirect_gpu_address,
    uint64_t tx, uint64_t ty, uint64_t tz
) {
    if (encoder == NULL) {
        return;
    }
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    MTLSize threads = MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz);
    [e dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirect_gpu_address
                        threadsPerThreadgroup:threads];
}

void bm_mtl4_enc_barrier(
    void *encoder,
    uint64_t after_stages,
    uint64_t before_stages,
    uint64_t visibility
) {
    if (encoder == NULL) {
        return;
    }
    id<MTL4CommandEncoder> e = (__bridge id<MTL4CommandEncoder>)encoder;
    [e barrierAfterEncoderStages:(MTLStages)after_stages
             beforeEncoderStages:(MTLStages)before_stages
               visibilityOptions:(MTL4VisibilityOptions)visibility];
}

void bm_mtl4_enc_queue_barrier(
    void *encoder,
    uint64_t after_queue_stages,
    uint64_t before_stages,
    uint64_t visibility
) {
    if (encoder == NULL) {
        return;
    }
    id<MTL4CommandEncoder> e = (__bridge id<MTL4CommandEncoder>)encoder;
    [e barrierAfterQueueStages:(MTLStages)after_queue_stages
                  beforeStages:(MTLStages)before_stages
             visibilityOptions:(MTL4VisibilityOptions)visibility];
}

void bm_mtl4_enc_producer_barrier(
    void *encoder,
    uint64_t after_stages,
    uint64_t before_queue_stages,
    uint64_t visibility
) {
    if (encoder == NULL) {
        return;
    }
    id<MTL4CommandEncoder> e = (__bridge id<MTL4CommandEncoder>)encoder;
    [e barrierAfterStages:(MTLStages)after_stages
        beforeQueueStages:(MTLStages)before_queue_stages
        visibilityOptions:(MTL4VisibilityOptions)visibility];
}

void bm_mtl4_enc_fill_buffer(void *encoder, void *buffer, uint64_t offset, uint64_t length, uint8_t value) {
    if (encoder == NULL || buffer == NULL || length == 0) {
        return;
    }
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    [e fillBuffer:buf range:NSMakeRange((NSUInteger)offset, (NSUInteger)length) value:value];
}

void bm_mtl4_enc_copy_buffer(
    void *encoder,
    void *src, uint64_t src_off,
    void *dst, uint64_t dst_off,
    uint64_t size
) {
    if (encoder == NULL || src == NULL || dst == NULL || size == 0) {
        return;
    }
    id<MTL4ComputeCommandEncoder> e = (__bridge id<MTL4ComputeCommandEncoder>)encoder;
    id<MTLBuffer> s = (__bridge id<MTLBuffer>)src;
    id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst;
    [e copyFromBuffer:s
         sourceOffset:(NSUInteger)src_off
             toBuffer:d
    destinationOffset:(NSUInteger)dst_off
                 size:(NSUInteger)size];
}

void bm_mtl4_arg_set_address(void *table, uint64_t gpu_address, uint64_t index) {
    if (table == NULL) {
        return;
    }
    id<MTL4ArgumentTable> t = (__bridge id<MTL4ArgumentTable>)table;
    [t setAddress:(MTLGPUAddress)gpu_address atIndex:(NSUInteger)index];
}

void bm_mtl4_arg_set_texture(void *table, void *texture, uint64_t index) {
    if (table == NULL || texture == NULL) {
        return;
    }
    id<MTL4ArgumentTable> t = (__bridge id<MTL4ArgumentTable>)table;
    id<MTLTexture> tex = (__bridge id<MTLTexture>)texture;
    [t setTexture:tex.gpuResourceID atIndex:(NSUInteger)index];
}

uint64_t bm_mtl_buffer_gpu_address(void *buffer) {
    if (buffer == NULL) {
        return 0;
    }
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer;
    return (uint64_t)buf.gpuAddress;
}

void bm_mtl4_renc_set_pipeline(void *renc, void *pso) {
    if (renc == NULL || pso == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    id<MTLRenderPipelineState> p = (__bridge id<MTLRenderPipelineState>)pso;
    [e setRenderPipelineState:p];
}

void bm_mtl4_renc_set_argument_table(void *renc, void *table, uint64_t stages) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    id<MTL4ArgumentTable> t = table ? (__bridge id<MTL4ArgumentTable>)table : nil;
    [e setArgumentTable:t atStages:(MTLRenderStages)stages];
}

void bm_mtl4_renc_set_viewport(
    void *renc,
    double ox, double oy, double w, double h,
    double znear, double zfar
) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    MTLViewport vp = { ox, oy, w, h, znear, zfar };
    [e setViewport:vp];
}

void bm_mtl4_renc_set_scissor(void *renc, uint64_t x, uint64_t y, uint64_t w, uint64_t h) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    MTLScissorRect rc = { (NSUInteger)x, (NSUInteger)y, (NSUInteger)w, (NSUInteger)h };
    [e setScissorRect:rc];
}

void bm_mtl4_renc_set_cull_mode(void *renc, uint64_t mode) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e setCullMode:(MTLCullMode)mode];
}

void bm_mtl4_renc_set_front_facing(void *renc, uint64_t winding) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e setFrontFacingWinding:(MTLWinding)winding];
}

void bm_mtl4_renc_set_triangle_fill_mode(void *renc, uint64_t fill_mode) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e setTriangleFillMode:(MTLTriangleFillMode)fill_mode];
}

void bm_mtl4_renc_set_depth_clip_mode(void *renc, uint64_t clip_mode) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e setDepthClipMode:(MTLDepthClipMode)clip_mode];
}

void bm_mtl4_renc_set_depth_bias(void *renc, float bias, float slope, float clamp) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e setDepthBias:bias slopeScale:slope clamp:clamp];
}

void bm_mtl4_renc_set_depth_stencil_state(void *renc, void *dss) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    id<MTLDepthStencilState> d = dss ? (__bridge id<MTLDepthStencilState>)dss : nil;
    [e setDepthStencilState:d];
}

void bm_mtl4_renc_set_stencil_ref(void *renc, uint32_t ref_val) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e setStencilReferenceValue:ref_val];
}

void bm_mtl4_renc_set_blend_color(void *renc, float r, float g, float b, float a) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e setBlendColorRed:r green:g blue:b alpha:a];
}

void bm_mtl4_renc_draw_primitives(
    void *renc,
    uint64_t prim,
    uint64_t vertex_start,
    uint64_t vertex_count,
    uint64_t instance_count,
    uint64_t base_instance
) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e drawPrimitives:(MTLPrimitiveType)prim
          vertexStart:(NSUInteger)vertex_start
          vertexCount:(NSUInteger)vertex_count
        instanceCount:(NSUInteger)instance_count
         baseInstance:(NSUInteger)base_instance];
}

void bm_mtl4_renc_draw_indexed(
    void *renc,
    uint64_t prim,
    uint64_t index_count,
    uint64_t index_type,
    uint64_t index_buffer_gpu_addr,
    uint64_t index_buffer_len,
    uint64_t instance_count,
    int64_t base_vertex,
    uint64_t base_instance
) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e drawIndexedPrimitives:(MTLPrimitiveType)prim
                  indexCount:(NSUInteger)index_count
                   indexType:(MTLIndexType)index_type
                 indexBuffer:(MTLGPUAddress)index_buffer_gpu_addr
           indexBufferLength:(NSUInteger)index_buffer_len
               instanceCount:(NSUInteger)instance_count
                  baseVertex:(NSInteger)base_vertex
                baseInstance:(NSUInteger)base_instance];
}

void bm_mtl4_renc_draw_primitives_indirect(void *renc, uint64_t prim, uint64_t indirect_gpu_addr) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e drawPrimitives:(MTLPrimitiveType)prim
       indirectBuffer:(MTLGPUAddress)indirect_gpu_addr];
}

void bm_mtl4_renc_draw_indexed_indirect(
    void *renc,
    uint64_t prim,
    uint64_t index_type,
    uint64_t index_buffer_gpu_addr,
    uint64_t index_buffer_len,
    uint64_t indirect_gpu_addr
) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    [e drawIndexedPrimitives:(MTLPrimitiveType)prim
                   indexType:(MTLIndexType)index_type
                 indexBuffer:(MTLGPUAddress)index_buffer_gpu_addr
           indexBufferLength:(NSUInteger)index_buffer_len
              indirectBuffer:(MTLGPUAddress)indirect_gpu_addr];
}

void bm_mtl4_renc_draw_mesh(
    void *renc,
    uint64_t gx, uint64_t gy, uint64_t gz,
    uint64_t ox, uint64_t oy, uint64_t oz,
    uint64_t mx, uint64_t my, uint64_t mz
) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    MTLSize groups = MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz);
    MTLSize obj = MTLSizeMake((NSUInteger)ox, (NSUInteger)oy, (NSUInteger)oz);
    MTLSize mesh = MTLSizeMake((NSUInteger)mx, (NSUInteger)my, (NSUInteger)mz);
    [e drawMeshThreadgroups:groups
     threadsPerObjectThreadgroup:obj
       threadsPerMeshThreadgroup:mesh];
}

void bm_mtl4_renc_draw_mesh_indirect(
    void *renc,
    uint64_t indirect_gpu_addr,
    uint64_t ox, uint64_t oy, uint64_t oz,
    uint64_t mx, uint64_t my, uint64_t mz
) {
    if (renc == NULL) {
        return;
    }
    id<MTL4RenderCommandEncoder> e = (__bridge id<MTL4RenderCommandEncoder>)renc;
    MTLSize obj = MTLSizeMake((NSUInteger)ox, (NSUInteger)oy, (NSUInteger)oz);
    MTLSize mesh = MTLSizeMake((NSUInteger)mx, (NSUInteger)my, (NSUInteger)mz);
    [e drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirect_gpu_addr
                  threadsPerObjectThreadgroup:obj
                    threadsPerMeshThreadgroup:mesh];
}

#pragma clang diagnostic pop

bool bm_mtl4_fx_temporal_supported(void *device) {
    if (device == NULL) {
        return false;
    }
    if (@available(macOS 26.0, *)) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (![dev respondsToSelector:@selector(newCompilerWithDescriptor:error:)]) {
            return false;
        }
        if (![MTLFXTemporalScalerDescriptor respondsToSelector:@selector(supportsMetal4FX:)]) {
            return false;
        }
        return [MTLFXTemporalScalerDescriptor supportsMetal4FX:dev];
    }
    return false;
}

void *bm_mtl4_new_compiler(void *device) {
    if (!bm_mtl4_available(device)) {
        return NULL;
    }
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
            if (![dev respondsToSelector:@selector(newCompilerWithDescriptor:error:)]) {
                return NULL;
            }
            MTL4CompilerDescriptor *desc = [MTL4CompilerDescriptor new];
            NSError *err = nil;
            id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:desc error:&err];
            (void)err;
            return (__bridge_retained void *)compiler;
        }
    }
    return NULL;
}

void *bm_mtl4_new_temporal_scaler(void *device, void *compiler, void *desc) {
    if (device == NULL || compiler == NULL || desc == NULL) {
        return NULL;
    }
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
            id<MTL4Compiler> comp = (__bridge id<MTL4Compiler>)compiler;
            MTLFXTemporalScalerDescriptor *d = (__bridge MTLFXTemporalScalerDescriptor *)desc;
            if (![d respondsToSelector:@selector(newTemporalScalerWithDevice:compiler:)]) {
                return NULL;
            }
            id<MTL4FXTemporalScaler> scaler = [d newTemporalScalerWithDevice:dev compiler:comp];
            return (__bridge_retained void *)scaler;
        }
    }
    return NULL;
}

void bm_mtl4_temporal_scaler_encode(void *scaler, void *command_buffer) {
    if (scaler == NULL || command_buffer == NULL) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4FXTemporalScaler> s = (__bridge id<MTL4FXTemporalScaler>)scaler;
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)command_buffer;
        if ([s respondsToSelector:@selector(encodeToCommandBuffer:)]) {
            [s encodeToCommandBuffer:cb];
        }
    }
}

#else // !__MAC_26_0

bool bm_mtl4_available(void *device) { (void)device; return false; }
void *bm_mtl4_new_command_queue(void *device) { (void)device; return NULL; }
void *bm_mtl4_new_command_allocator(void *device) { (void)device; return NULL; }
void *bm_mtl4_new_command_buffer(void *device) { (void)device; return NULL; }
void *bm_mtl4_new_argument_table(void *device, uint64_t max_buffers, uint64_t max_textures) {
    (void)device; (void)max_buffers; (void)max_textures; return NULL;
}
void bm_mtl4_release(void *obj) { (void)obj; }
void bm_mtl4_allocator_reset(void *allocator) { (void)allocator; }
void bm_mtl4_queue_add_residency_set(void *q, void *s) { (void)q; (void)s; }
void bm_mtl4_queue_remove_residency_set(void *q, void *s) { (void)q; (void)s; }
void bm_mtl4_queue_wait_event(void *q, void *e, uint64_t v) { (void)q; (void)e; (void)v; }
void bm_mtl4_queue_signal_event(void *q, void *e, uint64_t v) { (void)q; (void)e; (void)v; }
void bm_mtl4_queue_wait_drawable(void *q, void *d) { (void)q; (void)d; }
void bm_mtl4_queue_signal_drawable(void *q, void *d) { (void)q; (void)d; }
void bm_mtl4_drawable_present(void *d) { (void)d; }
void bm_mtl4_drawable_present_at_time(void *d, double at) { (void)d; (void)at; }
void bm_mtl4_cb_begin(void *cb, void *a) { (void)cb; (void)a; }
void bm_mtl4_cb_end(void *cb) { (void)cb; }
void bm_mtl4_cb_use_residency_set(void *cb, void *s) { (void)cb; (void)s; }
void *bm_mtl4_cb_compute_encoder(void *cb) { (void)cb; return NULL; }
void *bm_mtl4_cb_render_encoder(void *cb, void *rpd) { (void)cb; (void)rpd; return NULL; }
void bm_mtl4_commit(void *q, void *cb) { (void)q; (void)cb; }
typedef void (*bm_mtl4_feedback_fn)(void *ctx, bool failed, double gpu_start, double gpu_end);
void bm_mtl4_commit_batch_with_feedback(
    void *q, void *const *cbs, uint64_t n, void *ev, uint64_t v, bm_mtl4_feedback_fn on_complete, void *ctx
) {
    (void)q; (void)cbs; (void)n; (void)ev; (void)v;
    if (on_complete != NULL) { on_complete(ctx, true, 0.0, 0.0); }
}
void bm_mtl4_commit_with_feedback(
    void *q, void *cb, void *ev, uint64_t v, bm_mtl4_feedback_fn on_complete, void *ctx
) {
    (void)q; (void)cb; (void)ev; (void)v;
    if (on_complete != NULL) { on_complete(ctx, true, 0.0, 0.0); }
}
void bm_mtl4_commit_with_completion(void *q, void *cb, void *ev, uint64_t v) {
    (void)q; (void)cb; (void)ev; (void)v;
}
void bm_mtl4_enc_end(void *e) { (void)e; }
void bm_mtl4_enc_set_pipeline(void *e, void *p) { (void)e; (void)p; }
void bm_mtl4_enc_set_argument_table(void *e, void *t) { (void)e; (void)t; }
void bm_mtl4_enc_dispatch_threadgroups(
    void *e, uint64_t gx, uint64_t gy, uint64_t gz, uint64_t tx, uint64_t ty, uint64_t tz
) {
    (void)e; (void)gx; (void)gy; (void)gz; (void)tx; (void)ty; (void)tz;
}
void bm_mtl4_enc_dispatch_threads(
    void *e, uint64_t gx, uint64_t gy, uint64_t gz, uint64_t tx, uint64_t ty, uint64_t tz
) {
    (void)e; (void)gx; (void)gy; (void)gz; (void)tx; (void)ty; (void)tz;
}
void bm_mtl4_enc_dispatch_threadgroups_indirect(
    void *e, uint64_t addr, uint64_t tx, uint64_t ty, uint64_t tz
) {
    (void)e; (void)addr; (void)tx; (void)ty; (void)tz;
}
void bm_mtl4_enc_barrier(void *e, uint64_t a, uint64_t b, uint64_t v) {
    (void)e; (void)a; (void)b; (void)v;
}
void bm_mtl4_enc_queue_barrier(void *e, uint64_t a, uint64_t b, uint64_t v) {
    (void)e; (void)a; (void)b; (void)v;
}
void bm_mtl4_enc_fill_buffer(void *e, void *buf, uint64_t o, uint64_t l, uint8_t v) {
    (void)e; (void)buf; (void)o; (void)l; (void)v;
}
void bm_mtl4_enc_copy_buffer(
    void *e, void *s, uint64_t so, void *d, uint64_t dout, uint64_t sz
) {
    (void)e; (void)s; (void)so; (void)d; (void)dout; (void)sz;
}
void bm_mtl4_arg_set_address(void *t, uint64_t a, uint64_t i) { (void)t; (void)a; (void)i; }
void bm_mtl4_arg_set_texture(void *t, void *tex, uint64_t i) { (void)t; (void)tex; (void)i; }
uint64_t bm_mtl_buffer_gpu_address(void *b) { (void)b; return 0; }
void bm_mtl4_renc_set_pipeline(void *e, void *p) { (void)e; (void)p; }
void bm_mtl4_renc_set_argument_table(void *e, void *t, uint64_t s) { (void)e; (void)t; (void)s; }
void bm_mtl4_renc_set_viewport(void *e, double ox, double oy, double w, double h, double zn, double zf) {
    (void)e; (void)ox; (void)oy; (void)w; (void)h; (void)zn; (void)zf;
}
void bm_mtl4_renc_set_scissor(void *e, uint64_t x, uint64_t y, uint64_t w, uint64_t h) {
    (void)e; (void)x; (void)y; (void)w; (void)h;
}
void bm_mtl4_renc_set_cull_mode(void *e, uint64_t m) { (void)e; (void)m; }
void bm_mtl4_renc_set_front_facing(void *e, uint64_t w) { (void)e; (void)w; }
void bm_mtl4_renc_set_triangle_fill_mode(void *e, uint64_t f) { (void)e; (void)f; }
void bm_mtl4_renc_set_depth_clip_mode(void *e, uint64_t c) { (void)e; (void)c; }
void bm_mtl4_renc_set_depth_bias(void *e, float b, float s, float c) { (void)e; (void)b; (void)s; (void)c; }
void bm_mtl4_renc_set_depth_stencil_state(void *e, void *d) { (void)e; (void)d; }
void bm_mtl4_renc_set_stencil_ref(void *e, uint32_t r) { (void)e; (void)r; }
void bm_mtl4_renc_set_blend_color(void *e, float r, float g, float b, float a) {
    (void)e; (void)r; (void)g; (void)b; (void)a;
}
void bm_mtl4_renc_draw_primitives(void *e, uint64_t p, uint64_t vs, uint64_t vc, uint64_t ic, uint64_t bi) {
    (void)e; (void)p; (void)vs; (void)vc; (void)ic; (void)bi;
}
void bm_mtl4_renc_draw_indexed(
    void *e, uint64_t p, uint64_t ic, uint64_t it, uint64_t ib, uint64_t ibl,
    uint64_t inst, int64_t bv, uint64_t bi
) {
    (void)e; (void)p; (void)ic; (void)it; (void)ib; (void)ibl; (void)inst; (void)bv; (void)bi;
}
void bm_mtl4_renc_draw_primitives_indirect(void *e, uint64_t p, uint64_t ind) {
    (void)e; (void)p; (void)ind;
}
void bm_mtl4_renc_draw_indexed_indirect(
    void *e, uint64_t p, uint64_t it, uint64_t ib, uint64_t ibl, uint64_t ind
) {
    (void)e; (void)p; (void)it; (void)ib; (void)ibl; (void)ind;
}
void bm_mtl4_renc_draw_mesh(
    void *e, uint64_t gx, uint64_t gy, uint64_t gz,
    uint64_t ox, uint64_t oy, uint64_t oz,
    uint64_t mx, uint64_t my, uint64_t mz
) {
    (void)e; (void)gx; (void)gy; (void)gz; (void)ox; (void)oy; (void)oz; (void)mx; (void)my; (void)mz;
}
void bm_mtl4_renc_draw_mesh_indirect(
    void *e, uint64_t ind, uint64_t ox, uint64_t oy, uint64_t oz,
    uint64_t mx, uint64_t my, uint64_t mz
) {
    (void)e; (void)ind; (void)ox; (void)oy; (void)oz; (void)mx; (void)my; (void)mz;
}
void bm_mtl4_enc_producer_barrier(void *e, uint64_t a, uint64_t b, uint64_t v) {
    (void)e; (void)a; (void)b; (void)v;
}
bool bm_mtl4_fx_temporal_supported(void *device) { (void)device; return false; }
void *bm_mtl4_new_compiler(void *device) { (void)device; return NULL; }
void *bm_mtl4_new_temporal_scaler(void *device, void *compiler, void *desc) {
    (void)device; (void)compiler; (void)desc; return NULL;
}
void bm_mtl4_temporal_scaler_encode(void *scaler, void *cb) { (void)scaler; (void)cb; }

#endif // __MAC_26_0
