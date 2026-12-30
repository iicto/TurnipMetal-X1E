// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "Buffer.h"
#import "Heap.h"
#import "Sparse.h"
#import "Tensor.h"
#import "Texture.h"

@implementation AdrenoBuffer

- (instancetype)initWithDevice:(AdrenoDevice *)device length:(NSUInteger)length options:(MTLResourceOptions)options {
    if (!length || length > device->_gpu->limits.maxBufferBytes) {
        logRefusal([NSString stringWithFormat:@"a buffer of %lu bytes", length]);
        return nil;
    }
    AdrenoMemory *memory = [AdrenoMemory allocate:length
                                        alignment:bufferAlignment
                                          options:options
                                          tracked:isTracked(options)
                                        cacheable:true
                                           device:device];
    if (!memory) return nil;
    self = [self initInHeapOf:device memory:memory length:length options:options];
    [self bindAtOffset:0];
    return self;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device
                         bytes:(void *)bytes
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                   deallocator:(void (^)(void *, NSUInteger))deallocator {
    const MTLStorageMode storage = storageMode(options);
    if (!length || (storage != MTLStorageModeShared && storage != MTLStorageModeManaged)) {
        logRefusal([NSString stringWithFormat:@"a buffer over %lu bytes, storage mode %lu", length, storage]);
        return nil;
    }
    AdrenoMemory *memory = [AdrenoMemory importBytes:bytes
                                              length:length
                                             tracked:isTracked(options)
                                         deallocator:deallocator
                                              device:device];
    if (!memory) return nil;
    self = [self initInHeapOf:device memory:memory length:length options:options];
    [self bindAtOffset:0];
    return self;
}

- (instancetype)initWithDevice:(AdrenoDevice *)device
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                   sparseTiles:(NSUInteger)tileBytes {
    if (!length || !tileBytes || length > device->_gpu->limits.maxBufferBytes || storageMode(options) != MTLStorageModePrivate) {
        logRefusal([NSString stringWithFormat:@"a sparse buffer of %lu bytes, options %#lx", length, options]);
        return nil;
    }
    AdrenoMemory *addresses = [AdrenoMemory allocateAddresses:(length + tileBytes - 1) / tileBytes * tileBytes
                                                      tracked:isTracked(options)
                                                       device:device];
    if (!addresses) return nil;
    self = [self initInHeapOf:device memory:addresses length:length options:options];
    [self bindAtOffset:0];
    _sparse = std::make_unique<SparseTiles>(addresses, tileBytes);
    return self;
}

- (instancetype)initWithSurface:(AdrenoMemory *)surface {
    self = [self initInHeapOf:surface->_device
                       memory:surface
                       length:IOSurfaceGetAllocSize(surface->_surface)
                      options:MTLResourceStorageModeShared];
    [self bindAtOffset:0];
    return self;
}

- (instancetype)initInHeapOf:(AdrenoDevice *)device memory:(AdrenoMemory *)memory length:(NSUInteger)length options:(MTLResourceOptions)options {
    if ((self = [super initWithDevice:device memory:memory options:options])) _length = length;
    return self;
}

- (void)bindAtOffset:(NSUInteger)offset {
    _memoryOffset = _memory->_allocation.offset + offset;
    _address = _memory->_allocation.address + offset;
    if (const uint32_t slot = _isamSlot.load(std::memory_order_acquire))
        adreno::writeStorageBuffer(_device->_gpu, slot, _address, _length);
}

- (uint32_t)isamSlot {
    if (_sparse || !_length || _length > adreno::maxIsamBufferBytes || (_address & 3ULL) != 0)
        return 0;
    uint32_t slot = _isamSlot.load(std::memory_order_acquire);
    if (slot) return slot;
    const uint32_t made = adreno::reserveStorageBuffer(_device->_gpu, _address, _length);
    if (!made) return 0;
    uint32_t expected = 0;
    if (_isamSlot.compare_exchange_strong(expected, made, std::memory_order_acq_rel))
        return made;
    adreno::releaseSlot(_device->_gpu, made);
    return expected;
}

- (void)dealloc {
    if (const uint32_t slot = _isamSlot.load(std::memory_order_relaxed))
        adreno::releaseSlot(_device->_gpu, slot);
    [(AdrenoHeap *)_heap vacate:self];
}

- (NSUInteger)length { return _length; }
- (NSUInteger)allocatedSize {
    if (!_sparse) return super.allocatedSize;
    std::lock_guard lock(_device->_sparseLock);
    return _sparse->bytes();
}
- (uint64_t)gpuAddress { return _address; }
- (IOSurfaceRef)_aneIOSurface { return self.iosurface; }

- (void *)contents {
    char *contents = static_cast<char *>(_memory->_allocation.contents);
    return contents ? contents + _heapOffset : nullptr;
}

- (void)didModifyRange:(NSRange)range {}               // the CPU and the GPU share the memory

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow {
    return [[AdrenoTexture alloc] initWithBuffer:self descriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage {
    return [self newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];      // of one image
}

- (id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor offset:(NSUInteger)offset error:(NSError **)error {
    return [[AdrenoTensor alloc] initWithDevice:_device descriptor:descriptor buffer:self offset:offset error:error];
}

- (void)addDebugMarker:(NSString *)marker range:(NSRange)range {}
- (void)removeAllDebugMarkers {}

- (id<MTLBuffer>)newRemoteBufferViewForDevice:(id<MTLDevice>)device { return nil; }      // there is no other device
- (id<MTLBuffer>)remoteStorageBuffer { return nil; }
- (MTLBufferSparseTier)sparseBufferTier { return _sparse ? MTLBufferSparseTier1 : MTLBufferSparseTierNone; }

REFUSED_OBJECT(newTiledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow)

@end
