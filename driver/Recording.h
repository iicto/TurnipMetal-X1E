// SPDX-License-Identifier: BSD-2-Clause-Patent
// What is encoded for one command buffer, of Metal 3 or of Metal 4: the commands, what they need and wait for, and why they cannot run.
#pragma once
#import "Barriers.h"
#import "Upkeep.h"

#include <initializer_list>
#include <memory>
#include <os/lock.h>

NS_ASSUME_NONNULL_BEGIN

@class AdrenoEvent, AdrenoFence, AdrenoResidencySet;
class MeshMemory;

// What the driver does between commands, on a thread of the queue's: with the GPU done with those before, and before it begins those after,
// even if CALL gives the queue it gets here, which is not the one of the commands, jobs for them.
using QueueCall = void (^)(adreno::Queue *_Nonnull queue);

// The commands between two events: a submission waits before it starts and signals once it is done.
struct Segment {
    QueueCall _Nullable call;                          // before all of it
    VkCommandBuffer _Nullable commands;
    std::vector<adreno::EventPoint> waits, signals;
};

class Recording {
public:
    explicit Recording(AdrenoDevice *device);
    ~Recording();

    VkCommandBuffer commands();                        // to record in, outside any render pass
    void recordBarrier() { record(commands(), hazards.take()); }        // in front of the current scope
    // Does STEP in the current scope with the record at that address, and says what memory it reads and writes, where that is known.
    void step(adreno::Step step, uint64_t record, uint32_t width, uint32_t height, std::initializer_list<AdrenoMemory *_Nullable> read = {},
              AdrenoMemory *_Nullable written = nil);
    void step(adreno::Step step, uint64_t record, const adreno::Dispatch &grid);

    // These may be called on any thread. The first thing that could not be encoded is the failure, and none of the work runs.
    void fail(NSString *reason);
    void failWithoutMemoryFor(NSString *what);
    void failWith(NSError *error);
    void refuse(SEL method) { fail(NSStringFromSelector(method)); }
    NSError *_Nullable failure() const { return _failure; }
    void use(AdrenoResidencySet *set);

    void waitForEvent(AdrenoEvent *event, uint64_t value);
    void waitBeforeAll(AdrenoEvent *event, uint64_t value);
    void signalEvent(AdrenoEvent *event, uint64_t value);
    void call(QueueCall call);
    void updateFence(AdrenoFence *fence, Units after);
    void waitForFence(AdrenoFence *fence, Units before);

    void close();                                      // before it is submitted
    const std::vector<Segment> &segments() const { return _segments; }
    const std::vector<AdrenoResidencySet *> &residencySets() const { return _residencySets; }

    // 追踪当前命令缓冲区及历史上曾被 GPU 写入的 buffer 内存，防止 UBO-DIV-SPEC 读取过期 CPU 值。
    void markWritten(AdrenoMemory *memory) {
        if (!memory) return;
        memory->_gpuWritten.store(true, std::memory_order_relaxed);
        if (_writtenOverflow) return;
        for (AdrenoMemory *__unsafe_unretained existing : _writtenMemory) {
            if (existing == memory) return;
        }
        if (_writtenMemory.size() >= 64) {
            _writtenOverflow = true;
            return;
        }
        _writtenMemory.push_back(memory);
    }
    bool wasWritten(AdrenoMemory *memory) const {
        if (!memory) return false;
        if (memory->_gpuWritten.load(std::memory_order_relaxed) || _writtenOverflow) return true;
        for (AdrenoMemory *__unsafe_unretained existing : _writtenMemory) {
            if (existing == memory) return true;
        }
        return false;
    }

    struct Times { uint64_t start, end; };             // as mach_absolute_time
    Times finish(bool ran);                            // once the GPU is done with it, and it with what it used

    AdrenoDevice *__unsafe_unretained const device;
    Hazards hazards;
    Upkeep upkeep;
    std::unique_ptr<MeshMemory> meshMemory;            // once a pass has mesh draws
    uint32_t steps = 0;                                // each of which left another compute pipeline and other push constants behind

private:
    std::vector<Segment> _segments;
    std::vector<std::pair<AdrenoFence *, Units>> _updatedFences;        // and the units that did
    std::vector<AdrenoResidencySet *> _residencySets;
    std::vector<AdrenoMemory *__unsafe_unretained> _writtenMemory;
    bool _writtenOverflow = false;
    NSError *_Nullable _failure = nil;
    Slice _times = {};                                 // the GPU's, when it starts and when it is done
    os_unfair_lock _lock = OS_UNFAIR_LOCK_INIT;
};

NSError *commandBufferError(MTLCommandBufferError code, NSString *text);

NS_ASSUME_NONNULL_END
