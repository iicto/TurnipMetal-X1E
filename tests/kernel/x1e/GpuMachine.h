/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * tests/kernel/x1e/GpuMachine.h: Adreno X1-85 (A740 / 0x43050c01) 4-ring PM4
 * Type7 Command Processor model for TurnipMetal-X1E kernel host tests.
 *
 * Drives the real x1e_turnip::X1EAdrenoRings implementation: parses every PM4
 * Type7 packet emitted into the 4 ring buffers, validates packet odd parity,
 * executes CP_INDIRECT_BUFFER via GpuModel::runIb(), handles CP_EVENT_WRITE7
 * fence writes into memptrs, and models Level-1 context switch preemption via
 * CP_CONTEXT_SWITCH_CNTL / preemptRec / CP_CONTEXT_SWITCH_YIELD.
 */
#ifndef GPU_MACHINE_H
#define GPU_MACHINE_H

#include "GpuModel.h"
#include "X1EAdrenoRings.h"
#include <array>
#include <vector>

class Machine : public GpuModel {
    static constexpr uint32_t kRingDwords = x1e_turnip::kRingDwords;
    static constexpr uint64_t kIovaKernBase = 0xFFFFFF8000100000ULL;

    struct RingBacking {
        std::vector<uint32_t> ring;
        std::vector<uint32_t> memptrs;
        std::vector<uint8_t>  preemptRec;
        std::vector<uint8_t>  smmuInfo;
        uint32_t              savedRptr = 0u;
        bool                  pausedInIb = false;
        bool                  canPreemptAtPause = false;
    };

    std::array<RingBacking, GpuRings::Count> backing_;
    Progress progress_[GpuRings::Count];

    /* Simulated CP hardware registers */
    unsigned hwRing_ = GpuRings::Desktop;
    uint32_t hwWptr_ = 0u;
    uint32_t hwRptr_ = 0u;
    uint32_t ctxSwitchCntl_ = 0u;
    unsigned ctxSwitchTarget_ = GpuRings::Desktop;
    bool     hwHung_ = false;
    bool     keepalive_ = false;

    static Machine *self(void *context) { return static_cast<Machine *>(context); }

    static uint32_t getLe32(const uint8_t *at)
    {
        return static_cast<uint32_t>(at[0]) |
               (static_cast<uint32_t>(at[1]) << 8) |
               (static_cast<uint32_t>(at[2]) << 16) |
               (static_cast<uint32_t>(at[3]) << 24);
    }

    static void putLe32(uint8_t *at, uint32_t v)
    {
        at[0] = static_cast<uint8_t>(v);
        at[1] = static_cast<uint8_t>(v >> 8);
        at[2] = static_cast<uint8_t>(v >> 16);
        at[3] = static_cast<uint8_t>(v >> 24);
    }

    uint32_t readRingWord(unsigned r, uint32_t idx) const
    {
        return backing_[r].ring[idx & (kRingDwords - 1u)];
    }

    void completeContextSwitch()
    {
        const unsigned from = hwRing_;
        const unsigned to = ctxSwitchTarget_;
        CHECK(to < GpuRings::Count);

        /* Save current ring state into its L1 preemption record. */
        backing_[from].savedRptr = hwRptr_;
        putLe32(backing_[from].preemptRec.data() + 20u, hwRptr_);
        backing_[from].memptrs[0] = hwRptr_;

        /* Load target ring state from its L1 preemption record. */
        CHECK(getLe32(backing_[to].preemptRec.data() + 0u) == x1e_turnip::kPreemptRecordMagic);
        CHECK(getLe32(backing_[to].preemptRec.data() + 16u) == x1e_turnip::kRingCntl);
        const uint32_t targetWptr = getLe32(backing_[to].preemptRec.data() + 24u);
        const uint32_t targetRptr = backing_[to].savedRptr;

        hwRing_ = to;
        hwRptr_ = targetRptr & (kRingDwords - 1u);
        hwWptr_ = targetWptr & (kRingDwords - 1u);
        ctxSwitchCntl_ &= ~1u; /* Clear STOP -> hardware switch complete */
    }

    /* Try to perform a pending L1 preemption switch when CP is at a valid point. */
    bool serviceSwitchIfArmed()
    {
        if (!(ctxSwitchCntl_ & 1u) || hwHung_)
            return false;
        completeContextSwitch();
        rings.look(); /* Emulates CP_SW interrupt finalizing switch & restoring wptr */
        return true;
    }

public:
    x1e_turnip::X1EAdrenoRings rings;

    Machine()
    {
        CHECK(!space.prepare({39, 36, UINT64_C(1) << 39, UINT64_C(1) << 29, UINT64_C(1) << 39}, &root_));
        CHECK(!space.attach({this, root_,
            [](void *c, uint64_t iova, uint64_t bytes) {
                if (self(c)->asleep || self(c)->recovering)
                    return kIOReturnNotReady;
                for (uint64_t page = iova; page < iova + bytes; page += Page)
                    self(c)->flushPage(page);
                return kIOReturnSuccess;
            },
            [](void *c) {
                if (self(c)->recovering)
                    std::exchange(self(c)->recovering, nullptr)();
                return self(c)->asleep;
            },
            [](void *c) {
                self(c)->tlb_.clear();
                return kIOReturnSuccess;
            },
            [](void *c) { self(c)->root_ = 0; },
            [](void *c, uint64_t physical) { return self(c)->discard(physical); }}));

        x1e_turnip::X1ERingMem mem[GpuRings::Count]{};
        for (unsigned r = 0; r < GpuRings::Count; ++r) {
            backing_[r].ring.assign(kRingDwords, 0u);
            backing_[r].memptrs.assign(1024u, 0u);
            backing_[r].preemptRec.assign(256u, 0u); /* Header is 64 bytes */
            backing_[r].smmuInfo.assign(64u, 0u);

            mem[r].ringCpu = backing_[r].ring.data();
            mem[r].ringIova = kIovaKernBase + 0x20000ULL + r * 0x8000ULL;
            mem[r].memptrsCpu = backing_[r].memptrs.data();
            mem[r].memptrsIova = kIovaKernBase + 0x40000ULL + r * 0x1000ULL;
            mem[r].preemptRecCpu = backing_[r].preemptRec.data();
            mem[r].preemptRecIova = kIovaKernBase + 0x100000ULL + r * 0x420000ULL;
            mem[r].smmuInfoCpu = backing_[r].smmuInfo.data();
            mem[r].smmuInfoIova = kIovaKernBase + 0x50000ULL + r * 0x1000ULL;
        }

        x1e_turnip::X1ERingsOps ops{};
        ops.context = this;
        ops.writeWptr = [](void *c, uint32_t wptr) {
            Machine *m = self(c);
            m->hwWptr_ = wptr & (kRingDwords - 1u);
        };
        ops.readSwitchCntl = [](void *c) -> uint32_t {
            return self(c)->ctxSwitchCntl_;
        };
        ops.startSwitch = [](void *c, unsigned targetRing, uint32_t targetWptr, bool usesGmem) -> bool {
            Machine *m = self(c);
            if ((m->ctxSwitchCntl_ & 1u) || targetRing >= GpuRings::Count)
                return false;
            m->keepalive_ = true;
            m->ctxSwitchTarget_ = targetRing;
            /* Verify X1EAdrenoRings already programmed target preemptRec wptr */
            CHECK(getLe32(m->backing_[targetRing].preemptRec.data() + 24u) == targetWptr);
            m->ctxSwitchCntl_ = (1u << 0) | (1u << 6) | (1u << 9) | (usesGmem ? (1u << 8) : 0u);
            return true;
        };
        ops.endSwitch = [](void *c, unsigned) {
            self(c)->keepalive_ = false;
        };
        ops.isIdleAtWptr = [](void *c, uint32_t *outHwWptr) -> bool {
            Machine *m = self(c);
            if (m->hwHung_ || m->hwRptr_ != m->hwWptr_)
                return false;
            if (outHwWptr)
                *outHwWptr = m->hwWptr_;
            return true;
        };
        ops.irqEnabled = [](void *) -> bool { return true; };
        ops.barrier = [](void *) {};
        ops.onSwitchTimeout = [](void *, unsigned) {};

        CHECK(rings.init(mem, ops, true));
        restart();
    }

    uint32_t onRing(unsigned ring) const { return rings.pending(ring); }

    bool step()
    {
        for (;;) {
            rings.look();
            if (hwHung_)
                return false;

            /* If paused inside an IB and a preemption request arrived, L1 preempt saves and switches. */
            if (backing_[hwRing_].pausedInIb && (ctxSwitchCntl_ & 1u)) {
                serviceSwitchIfArmed();
                continue;
            }

            /* If current ring has no unread dwords, either switch away if armed or we are idle. */
            if (hwRptr_ == hwWptr_) {
                if (serviceSwitchIfArmed())
                    continue;
                return false;
            }

            const uint32_t hdr = readRingWord(hwRing_, hwRptr_);
            CHECK((hdr >> 28) == 7u);
            const uint32_t opcode = (hdr >> 16) & 0x7Fu;
            const uint32_t count = hdr & 0x3FFFu;
            CHECK(((hdr >> 23) & 1u) == x1e_turnip::oddParity(opcode));
            CHECK(((hdr >> 15) & 1u) == x1e_turnip::oddParity(count));
            const uint32_t pktDwords = 1u + count;

            const auto arg = [&](uint32_t idx) -> uint32_t {
                return readRingWord(hwRing_, hwRptr_ + 1u + idx);
            };

            if (opcode == 0x3Fu) {
                /* CP_INDIRECT_BUFFER */
                CHECK(count == 3u);
                const uint64_t iova = static_cast<uint64_t>(arg(0)) | (static_cast<uint64_t>(arg(1)) << 32);
                const uint32_t dwords = arg(2);
                const Ran result = runIb(iova, dwords, progress_[hwRing_]);
                if (result == Ran::Hung) {
                    hwHung_ = true;
                    return false;
                }
                if (result == Ran::Paused) {
                    backing_[hwRing_].pausedInIb = true;
                    return false;
                }
                backing_[hwRing_].pausedInIb = false;
                hwRptr_ = (hwRptr_ + pktDwords) & (kRingDwords - 1u);
                backing_[hwRing_].memptrs[0] = hwRptr_;
                continue;
            }

            if (opcode == 0x6Bu) {
                /* CP_CONTEXT_SWITCH_YIELD */
                CHECK(count == 4u);
                hwRptr_ = (hwRptr_ + pktDwords) & (kRingDwords - 1u);
                backing_[hwRing_].memptrs[0] = hwRptr_;
                if (ctxSwitchCntl_ & 1u)
                    serviceSwitchIfArmed();
                continue;
            }

            if (opcode == 0x46u && count == 4u) {
                /* CP_EVENT_WRITE7 with write enabled (BR fence +4 or BV fence +12) */
                const uint32_t ctrl = arg(0);
                const uint64_t addr = static_cast<uint64_t>(arg(1)) | (static_cast<uint64_t>(arg(2)) << 32);
                const uint32_t val = arg(3);
                hwRptr_ = (hwRptr_ + pktDwords) & (kRingDwords - 1u);
                backing_[hwRing_].memptrs[0] = hwRptr_;

                if (ctrl & (1u << 27)) {
                    const uint64_t mBase = kIovaKernBase + 0x40000ULL + hwRing_ * 0x1000ULL;
                    if (addr == mBase + 12u) {
                        __atomic_store_n(&backing_[hwRing_].memptrs[3], val, __ATOMIC_RELEASE);
                    } else if (addr == mBase + 4u) {
                        __atomic_store_n(&backing_[hwRing_].memptrs[1], val, __ATOMIC_RELEASE);
                        /* Drain trailing epilogue packets (BOTH + IFPC on + YIELD) of this submission. */
                        while (hwRptr_ != hwWptr_) {
                            const uint32_t thdr = readRingWord(hwRing_, hwRptr_);
                            const uint32_t top = (thdr >> 16) & 0x7Fu;
                            const uint32_t tcnt = thdr & 0x3FFFu;
                            if (top != 0x17u && top != 0x65u && top != 0x6Bu && top != 0x12u)
                                break;
                            hwRptr_ = (hwRptr_ + 1u + tcnt) & (kRingDwords - 1u);
                            backing_[hwRing_].memptrs[0] = hwRptr_;
                            if (top == 0x6Bu) {
                                if (ctxSwitchCntl_ & 1u)
                                    serviceSwitchIfArmed();
                                break;
                            }
                        }
                        return true;
                    }
                }
                continue;
            }

            /* All other validated control/cache/preempt packets advance rptr cleanly. */
            if (opcode == 0x14u) {
                /* CP_WAIT_TIMESTAMP: verify BV fence has been written */
                CHECK(count == 4u);
                const uint32_t expect = arg(3);
                CHECK(__atomic_load_n(&backing_[hwRing_].memptrs[3], __ATOMIC_ACQUIRE) == expect);
            } else if (opcode == 0x56u) {
                CHECK(count == 12u);
            } else if (opcode == 0x55u) {
                CHECK(count == 3u);
            } else if (opcode == 0x17u || opcode == 0x46u || opcode == 0x65u) {
                CHECK(count == 1u);
            } else if (opcode == 0x26u || opcode == 0x12u) {
                CHECK(count == 0u);
            } else {
                CHECK(!"unexpected PM4 Type7 opcode in X1EAdrenoRings");
            }

            hwRptr_ = (hwRptr_ + pktDwords) & (kRingDwords - 1u);
            backing_[hwRing_].memptrs[0] = hwRptr_;
        }
    }

    void wipe()
    {
        rings.stop();
        hwHung_ = false;
        ctxSwitchCntl_ = 0u;
        keepalive_ = false;
    }

    void restart()
    {
        for (Progress &p : progress_)
            p = {};
        for (RingBacking &b : backing_) {
            b.savedRptr = 0u;
            b.pausedInIb = false;
            b.canPreemptAtPause = false;
        }
        tlb_.clear();
        hwRing_ = GpuRings::Desktop;
        hwWptr_ = 0u;
        hwRptr_ = 0u;
        ctxSwitchCntl_ = 0u;
        ctxSwitchTarget_ = GpuRings::Desktop;
        hwHung_ = false;
        keepalive_ = false;
        rings.reset(true, root_, 2u);
    }
};

#endif /* GPU_MACHINE_H */
