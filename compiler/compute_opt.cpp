// SPDX-License-Identifier: BSD-2-Clause-Patent
// Compute NIR 前端优化管线：除数特化/反射、只读 global load 提升、LSR、安全局部循环展开、24 位地址乘法与 SFU 下沉。
#include "compute_opt.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"

namespace compiler {

namespace {

bool envDisabled(const char *name) {
    const char *e = std::getenv(name);
    return e && e[0] == '1';
}

bool optDisabled(const shader::CompileKey &key, uint32_t flag, const char *envName) {
    return (key.optDisableFlags & flag) != 0u || envDisabled(envName);
}

bool isBlockInLoop(const nir_block *blk, const nir_loop *loop) {
    for (const nir_cf_node *p = blk ? blk->cf_node.parent : nullptr; p; p = p->parent) {
        if (p == &loop->cf_node) return true;
    }
    return false;
}

bool blockIsInsideAnyLoop(const nir_block *blk) {
    for (const nir_cf_node *p = blk ? blk->cf_node.parent : nullptr; p; p = p->parent) {
        if (p->type == nir_cf_node_loop) return true;
    }
    return false;
}

bool defStrictlyDominatesBlock(nir_def *d, nir_block *target) {
    if (!d) return false;
    nir_instr *ins = nir_def_instr(d);
    if (!ins || !ins->block) return false;
    return nir_block_dominates(ins->block, target);
}

void collectLoopsInCfList(struct exec_list *cfList, std::vector<nir_loop *> &out, bool innermostOnly) {
    foreach_list_typed(nir_cf_node, node, node, cfList) {
        if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            collectLoopsInCfList(&nif->then_list, out, innermostOnly);
            collectLoopsInCfList(&nif->else_list, out, innermostOnly);
        } else if (node->type == nir_cf_node_loop) {
            nir_loop *loop = nir_cf_node_as_loop(node);
            const size_t before = out.size();
            collectLoopsInCfList(&loop->body, out, innermostOnly);
            if (!innermostOnly || out.size() == before) {
                out.push_back(loop);
            }
        }
    }
}

bool allUsesInsideLoop(nir_def *d, nir_loop *loop) {
    nir_foreach_use_including_if(u, d) {
        if (nir_src_is_if(u)) {
            nir_if *nif = nir_src_use_if(u);
            bool inLoop = false;
            for (const nir_cf_node *p = nif->cf_node.parent; p; p = p->parent) {
                if (p == &loop->cf_node) {
                    inLoop = true;
                    break;
                }
            }
            if (!inLoop) return false;
        } else {
            nir_instr *ins = nir_src_use_instr(u);
            if (!ins || !ins->block || !isBlockInLoop(ins->block, loop)) return false;
        }
    }
    return true;
}

inline bool isGlobalLoad(nir_intrinsic_op op) {
    return op == nir_intrinsic_load_global || op == nir_intrinsic_load_global_constant;
}
inline bool isGlobalLoadOffset(nir_intrinsic_op op) {
    return op == nir_intrinsic_load_global_offset || op == nir_intrinsic_load_global_constant_offset;
}
inline bool isAnyGlobalLoad(nir_intrinsic_op op) {
    return isGlobalLoad(op) || isGlobalLoadOffset(op);
}

struct ScalarRef {
    nir_def *def = nullptr;
    unsigned comp = 0;
};

ScalarRef chaseScalar(nir_def *d, unsigned comp, int depth = 0) {
    if (!d || depth > 12 || comp >= d->num_components) return {nullptr, 0};
    nir_instr *ins = nir_def_instr(d);
    if (!ins || ins->type != nir_instr_type_alu) return {d, comp};
    const auto *alu = nir_instr_as_alu(ins);
    if (alu->op == nir_op_mov) {
        return chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
    }
    if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
        return chaseScalar(alu->src[comp].src.ssa, alu->src[comp].swizzle[0], depth + 1);
    }
    return {d, comp};
}

bool matchRecordAddressComp(const ScalarRef &r, unsigned wantComp) {
    if (!r.def) return false;
    nir_instr *ins = nir_def_instr(r.def);
    if (!ins || ins->type != nir_instr_type_intrinsic) return false;
    const auto *intr = nir_instr_as_intrinsic(ins);
    if (intr->intrinsic == nir_intrinsic_load_push_constant) {
        const ScalarRef po = chaseScalar(intr->src[0].ssa, 0u);
        if (!po.def || nir_def_instr(po.def)->type != nir_instr_type_load_const) return false;
        const uint64_t poff = nir_instr_as_load_const(nir_def_instr(po.def))->value[po.comp].u64;
        const uint64_t off = uint64_t(nir_intrinsic_base(intr)) + poff + uint64_t(r.comp) * 4u;
        return off == shader::recordAddressOffset(shader::Stage::Compute) + uint64_t(wantComp) * 4u;
    }
    return false;
}

bool matchRecordAddress(nir_def *d, int depth = 0) {
    if (!d || depth > 8) return false;
    nir_instr *ins = nir_def_instr(d);
    if (!ins || ins->type != nir_instr_type_alu) return false;
    const auto *alu = nir_instr_as_alu(ins);
    if (alu->op == nir_op_mov) return matchRecordAddress(alu->src[0].src.ssa, depth + 1);
    if (alu->op == nir_op_pack_64_2x32) {
        const ScalarRef lo = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[0], depth + 1);
        const ScalarRef hi = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[1], depth + 1);
        return matchRecordAddressComp(lo, 0u) && matchRecordAddressComp(hi, 1u);
    }
    if (alu->op == nir_op_pack_64_2x32_split) {
        const ScalarRef lo = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[0], depth + 1);
        const ScalarRef hi = chaseScalar(alu->src[1].src.ssa, alu->src[1].swizzle[0], depth + 1);
        return matchRecordAddressComp(lo, 0u) && matchRecordAddressComp(hi, 1u);
    }
    return false;
}

bool matchRecordAddrPlusOffset(nir_def *d, uint64_t &outOff, int depth = 0) {
    if (!d || depth > 8) return false;
    if (matchRecordAddress(d, depth)) {
        outOff = 0;
        return true;
    }
    nir_instr *ins = nir_def_instr(d);
    if (!ins || ins->type != nir_instr_type_alu) return false;
    const auto *alu = nir_instr_as_alu(ins);
    if (alu->op == nir_op_mov) return matchRecordAddrPlusOffset(alu->src[0].src.ssa, outOff, depth + 1);
    if (alu->op == nir_op_iadd) {
        uint64_t baseOff = 0;
        const ScalarRef c1 = chaseScalar(alu->src[1].src.ssa, alu->src[1].swizzle[0], depth + 1);
        if (c1.def && nir_def_instr(c1.def)->type == nir_instr_type_load_const &&
            matchRecordAddrPlusOffset(alu->src[0].src.ssa, baseOff, depth + 1)) {
            outOff = baseOff + nir_instr_as_load_const(nir_def_instr(c1.def))->value[c1.comp].u64;
            return true;
        }
        const ScalarRef c0 = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[0], depth + 1);
        if (c0.def && nir_def_instr(c0.def)->type == nir_instr_type_load_const &&
            matchRecordAddrPlusOffset(alu->src[1].src.ssa, baseOff, depth + 1)) {
            outOff = baseOff + nir_instr_as_load_const(nir_def_instr(c0.def))->value[c0.comp].u64;
            return true;
        }
    }
    return false;
}

bool matchRecordLoadByteOffset(const nir_intrinsic_instr *intr, uint32_t &outByteOff) {
    if (isGlobalLoadOffset(intr->intrinsic)) {
        const ScalarRef offRef = chaseScalar(intr->src[1].ssa, 0u);
        if (!offRef.def || nir_def_instr(offRef.def)->type != nir_instr_type_load_const) return false;
        const uint64_t offImm = nir_instr_as_load_const(nir_def_instr(offRef.def))->value[offRef.comp].u64;
        uint64_t addrOff = 0;
        if (!matchRecordAddrPlusOffset(intr->src[0].ssa, addrOff)) return false;
        const uint32_t shift = nir_intrinsic_offset_shift(intr);
        const uint64_t off = addrOff + ((uint64_t(nir_intrinsic_base(intr)) + offImm) << shift);
        if (off <= UINT32_MAX) {
            outByteOff = uint32_t(off);
            return true;
        }
        return false;
    }
    if (isGlobalLoad(intr->intrinsic)) {
        uint64_t addrOff = 0;
        if (!matchRecordAddrPlusOffset(intr->src[0].ssa, addrOff)) return false;
        if (addrOff <= UINT32_MAX) {
            outByteOff = uint32_t(addrOff);
            return true;
        }
    }
    return false;
}

bool matchRecordWordOffsetComp(const ScalarRef &r, uint32_t &outByteOff) {
    if (!r.def) return false;
    nir_instr *ins = nir_def_instr(r.def);
    if (!ins || ins->type != nir_instr_type_intrinsic) return false;
    const auto *intr = nir_instr_as_intrinsic(ins);
    uint32_t baseOff = 0;
    if (!matchRecordLoadByteOffset(intr, baseOff)) return false;
    if (intr->def.bit_size == 32u) {
        outByteOff = baseOff + r.comp * 4u;
        return true;
    }
    return false;
}

bool slotForRecordOffset(const shader::Arguments &args, uint32_t byteOff, uint32_t &outSlot) {
    uint32_t mask = args.buffers;
    while (mask) {
        const unsigned n = unsigned(__builtin_ctz(mask));
        mask &= mask - 1u;
        if (args.bufferOffset(n) == byteOff) {
            outSlot = n;
            return true;
        }
    }
    return false;
}

// 从 64-bit global base 指针回溯 Metal 参数记录中的 buffer slot（不支持 buffersApart）。
// 兼容 vec2/vec3/vec4 合并读取后的 mov.xy/mov.zw 切片与 pack_64_2x32 / pack_64_2x32_split。
bool extractRecordBufferSlot(nir_def *addr, const shader::Arguments &args, uint32_t &outSlot, int depth = 0) {
    if (!addr || args.buffersApart || depth > 12) return false;
    nir_instr *ins = nir_def_instr(addr);
    if (!ins) return false;
    if (ins->type == nir_instr_type_intrinsic) {
        const auto *intr = nir_instr_as_intrinsic(ins);
        uint32_t off = 0;
        if (isAnyGlobalLoad(intr->intrinsic) &&
            intr->def.bit_size == 64 && intr->def.num_components == 1 &&
            matchRecordLoadByteOffset(intr, off) && slotForRecordOffset(args, off, outSlot)) {
            return true;
        }
        return false;
    }
    if (ins->type != nir_instr_type_alu) return false;
    const auto *alu = nir_instr_as_alu(ins);
    if (alu->op == nir_op_mov) {
        return extractRecordBufferSlot(alu->src[0].src.ssa, args, outSlot, depth + 1);
    }
    if (alu->op == nir_op_pack_64_2x32) {
        const ScalarRef lo = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[0], depth + 1);
        const ScalarRef hi = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[1], depth + 1);
        uint32_t loOff = 0, hiOff = 0;
        if (matchRecordWordOffsetComp(lo, loOff) && matchRecordWordOffsetComp(hi, hiOff) &&
            hiOff == loOff + 4u && slotForRecordOffset(args, loOff, outSlot)) {
            return true;
        }
        return false;
    }
    if (alu->op == nir_op_pack_64_2x32_split) {
        const ScalarRef lo = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[0], depth + 1);
        const ScalarRef hi = chaseScalar(alu->src[1].src.ssa, alu->src[1].swizzle[0], depth + 1);
        uint32_t loOff = 0, hiOff = 0;
        if (matchRecordWordOffsetComp(lo, loOff) && matchRecordWordOffsetComp(hi, hiOff) &&
            hiOff == loOff + 4u && slotForRecordOffset(args, loOff, outSlot)) {
            return true;
        }
        return false;
    }
    if (alu->op == nir_op_iadd) {
        if (extractRecordBufferSlot(alu->src[0].src.ssa, args, outSlot, depth + 1)) return true;
        if (extractRecordBufferSlot(alu->src[1].src.ssa, args, outSlot, depth + 1)) return true;
    }
    return false;
}

bool computeGlobalOffsetBytes(const nir_intrinsic_instr *intr, uint32_t &outBytes) {
    if (!nir_src_is_const(intr->src[1])) return false;
    const uint32_t shift = nir_intrinsic_offset_shift(intr);
    const uint64_t off = (uint64_t(nir_intrinsic_base(intr)) + nir_src_as_uint(intr->src[1])) << shift;
    if (off > 4092ULL) return false;
    outBytes = uint32_t(off);
    return true;
}

struct WriteSummary {
    bool hasDeviceBarrier = false;
    bool hasUnknownWrite = false;
    uint32_t writtenSlots = 0;
};

WriteSummary scanBufferWrites(nir_shader *nir, const shader::Arguments &args) {
    WriteSummary ws;
    ws.writtenSlots = 0;
    nir_foreach_function_impl(impl, nir) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type == nir_instr_type_call) { ws.hasUnknownWrite = true; continue; }
                if (instr->type != nir_instr_type_intrinsic) continue;
                const auto *intr = nir_instr_as_intrinsic(instr);
                switch (intr->intrinsic) {
                case nir_intrinsic_store_global_offset: {
                    uint32_t slot = 0;
                    if (extractRecordBufferSlot(intr->src[1].ssa, args, slot) && slot < 31u)
                        ws.writtenSlots |= (1u << slot);
                    else
                        ws.hasUnknownWrite = true;
                    break;
                }
                case nir_intrinsic_store_global: {
                    uint32_t slot = 0;
                    if (extractRecordBufferSlot(intr->src[1].ssa, args, slot) && slot < 31u)
                        ws.writtenSlots |= (1u << slot);
                    else
                        ws.hasUnknownWrite = true;
                    break;
                }
                case nir_intrinsic_global_atomic:
                case nir_intrinsic_global_atomic_swap: {
                    uint32_t slot = 0;
                    if (extractRecordBufferSlot(intr->src[0].ssa, args, slot) && slot < 31u)
                        ws.writtenSlots |= (1u << slot);
                    else
                        ws.hasUnknownWrite = true;
                    break;
                }
                case nir_intrinsic_store_ssbo:
                case nir_intrinsic_ssbo_atomic:
                case nir_intrinsic_ssbo_atomic_swap:
                    ws.hasUnknownWrite = true;
                    break;
                case nir_intrinsic_store_deref:
                case nir_intrinsic_deref_atomic:
                case nir_intrinsic_deref_atomic_swap: {
                    auto *drf = nir_src_as_deref(intr->src[0]);
                    if (drf && nir_deref_mode_may_be(drf, nir_var_mem_global))
                        ws.hasUnknownWrite = true;
                    break;
                }
                case nir_intrinsic_barrier: {
                    const uint32_t modes = uint32_t(nir_intrinsic_memory_modes(intr));
                    if (modes & (nir_var_mem_ssbo | nir_var_mem_global))
                        ws.hasDeviceBarrier = true;
                    break;
                }
                default:
                    break;
                }
            }
        }
    }
    if (ws.hasUnknownWrite) ws.writtenSlots |= args.writtenBuffers;
    return ws;
}

// 1. 常量除数特化与反射 + workgroup_size 相关除数/循环标志反射
void applyAndReflectDivSpecs(nir_shader *nir, const shader::CompileKey &key, shader::CompiledStage &stage) {
    if (nir->info.stage != MESA_SHADER_COMPUTE) return;

    // 统一标记计算着色器是否包含循环（供 CS-TPG-SPEC 判定复杂度）
    nir_foreach_function_impl(impl, nir) {
        std::vector<nir_loop *> allLoops;
        collectLoopsInCfList(&impl->body, allLoops, false);
        if (!allLoops.empty()) {
            stage.tpgSpecFlags |= shader::tpgSpecHasLoop;
            break;
        }
    }

    if (optDisabled(key, shader::optDisableUboDivSpec, "TURNIP_DISABLE_UBO_DIV_SPEC")) return;

    // 反射可变工作组大小是否参与除法或循环控制（供 CS-TPG-SPEC 使用）
    if (nir->info.workgroup_size_variable) {
        std::unordered_set<const nir_def *> wgsDefs;
        nir_foreach_function_impl(impl, nir) {
            for (int pass = 0; pass < 3; ++pass) {
                nir_foreach_block(block, impl) {
                    nir_foreach_instr(instr, block) {
                        if (instr->type == nir_instr_type_intrinsic) {
                            const auto *intr = nir_instr_as_intrinsic(instr);
                            if (intr->intrinsic == nir_intrinsic_load_workgroup_size)
                                wgsDefs.insert(&intr->def);
                        } else if (instr->type == nir_instr_type_alu) {
                            const auto *alu = nir_instr_as_alu(instr);
                            if (alu->def.bit_size == 32u || alu->def.bit_size == 16u || alu->def.bit_size == 1u) {
                                const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                                for (unsigned s = 0; s < nsrc; ++s) {
                                    if (wgsDefs.count(alu->src[s].src.ssa)) {
                                        if (wgsDefs.size() < 256u) wgsDefs.insert(&alu->def);
                                        break;
                                    }
                                }
                            }
                        } else if (instr->type == nir_instr_type_phi) {
                            const auto *phi = nir_instr_as_phi(instr);
                            nir_foreach_phi_src(psrc, phi) {
                                if (wgsDefs.count(psrc->src.ssa)) {
                                    if (wgsDefs.size() < 256u) wgsDefs.insert(&phi->def);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!wgsDefs.empty()) {
                nir_foreach_block(block, impl) {
                    nir_foreach_instr(instr, block) {
                        if (instr->type != nir_instr_type_alu) continue;
                        const auto *alu = nir_instr_as_alu(instr);
                        if ((alu->op == nir_op_idiv || alu->op == nir_op_irem || alu->op == nir_op_imod ||
                             alu->op == nir_op_udiv || alu->op == nir_op_umod) &&
                            alu->def.bit_size == 32u && !nir_src_is_const(alu->src[1].src) &&
                            wgsDefs.count(alu->src[1].src.ssa)) {
                            stage.tpgSpecFlags |= shader::tpgSpecWgsIdiv;
                        }
                    }
                }
                std::function<void(struct exec_list *)> scanLoops = [&](struct exec_list *lst) {
                    foreach_list_typed(nir_cf_node, node, node, lst) {
                        if (node->type == nir_cf_node_if) {
                            nir_if *nif = nir_cf_node_as_if(node);
                            scanLoops(&nif->then_list);
                            scanLoops(&nif->else_list);
                        } else if (node->type == nir_cf_node_loop) {
                            nir_loop *loop = nir_cf_node_as_loop(node);
                            if (nir_block *hdr = nir_loop_first_block(loop)) {
                                nir_foreach_phi(phi, hdr) {
                                    nir_foreach_phi_src(ps, phi) {
                                        if (wgsDefs.count(ps->src.ssa))
                                            stage.tpgSpecFlags |= shader::tpgSpecWgsLoop;
                                    }
                                }
                            }
                            foreach_list_typed(nir_cf_node, lnode, node, &loop->body) {
                                if (lnode->type == nir_cf_node_if) {
                                    if (wgsDefs.count(nir_cf_node_as_if(lnode)->condition.ssa))
                                        stage.tpgSpecFlags |= shader::tpgSpecWgsLoop;
                                }
                            }
                            scanLoops(&loop->body);
                        }
                    }
                };
                scanLoops(&impl->body);
            }
        }
    }

    if (stage.arguments.buffersApart) return;

    bool hasSpecs = false;
    for (uint32_t i = 0; i < shader::maxDivSpecs; ++i) {
        if (key.divSpecs[i].valid) {
            hasSpecs = true;
            break;
        }
    }

    const WriteSummary ws = scanBufferWrites(nir, stage.arguments);
    if (hasSpecs) {
        if (ws.hasDeviceBarrier || ws.hasUnknownWrite) return;
        auto findSpec = [&](uint32_t slot, uint32_t byteOff, uint32_t &outVal) -> bool {
            for (uint32_t i = 0; i < shader::maxDivSpecs; ++i) {
                const auto &sp = key.divSpecs[i];
                if (sp.valid && sp.slot == slot && sp.offset == byteOff) {
                    outVal = sp.value;
                    return true;
                }
            }
            return false;
        };

        bool progress = false;
        nir_foreach_function_impl(impl, nir) {
            bool implProg = false;
            nir_foreach_block(block, impl) {
                nir_foreach_instr_safe(instr, block) {
                    if (instr->type != nir_instr_type_intrinsic) continue;
                    auto *intr = nir_instr_as_intrinsic(instr);
                    if (!isAnyGlobalLoad(intr->intrinsic)) continue;
                    if (intr->def.bit_size != 32u || intr->def.num_components > 4u) continue;
                    uint32_t slot = 0, baseOff = 0;
                    if (!extractRecordBufferSlot(intr->src[0].ssa, stage.arguments, slot) || slot >= 31u) continue;
                    if ((ws.writtenSlots & (1u << slot)) != 0u) continue;
                    if (isGlobalLoadOffset(intr->intrinsic)) {
                        if (!computeGlobalOffsetBytes(intr, baseOff)) continue;
                    } else {
                        nir_def *addr = intr->src[0].ssa;
                        nir_instr *ains = nir_def_instr(addr);
                        uint64_t constOff = 0;
                        if (ains && ains->type == nir_instr_type_alu && nir_instr_as_alu(ains)->op == nir_op_iadd) {
                            const auto *alu = nir_instr_as_alu(ains);
                            if (nir_src_is_const(alu->src[1].src)) constOff = nir_src_as_uint(alu->src[1].src);
                            else if (nir_src_is_const(alu->src[0].src)) constOff = nir_src_as_uint(alu->src[0].src);
                        }
                        if (constOff > 4092ULL) continue;
                        baseOff = uint32_t(constOff);
                    }

                    const uint32_t nc = intr->def.num_components;
                    bool anyHit = false;
                    uint32_t vals[4]{};
                    bool hit[4]{};
                    for (uint32_t c = 0; c < nc; ++c) {
                        if (findSpec(slot, baseOff + c * 4u, vals[c])) {
                            hit[c] = true;
                            anyHit = true;
                        }
                    }
                    if (!anyHit) continue;
                    nir_builder b = nir_builder_at(nir_before_instr(instr));
                    if (nc == 1u) {
                        nir_def_rewrite_uses(&intr->def, nir_imm_int(&b, int(vals[0])));
                        nir_instr_remove(instr);
                    } else {
                        b.cursor = nir_after_instr(instr);
                        nir_def *lanes[4]{};
                        bool allHit = true;
                        for (uint32_t c = 0; c < nc; ++c) {
                            if (hit[c]) {
                                lanes[c] = nir_imm_int(&b, int(vals[c]));
                            } else {
                                lanes[c] = nir_channel(&b, &intr->def, c);
                                allHit = false;
                            }
                        }
                        nir_def *rep = nir_vec(&b, lanes, nc);
                        nir_def_rewrite_uses_after(&intr->def, rep);
                        if (allHit) nir_instr_remove(instr);
                    }
                    implProg = true;
                }
            }
            if (implProg) {
                (void)nir_progress(true, impl, nir_metadata_control_flow);
                progress = true;
            }
        }
        if (progress) {
            for (int iter = 0; iter < 3; ++iter) {
                bool p = false;
                p |= nir_opt_copy_prop(nir);
                p |= nir_opt_constant_folding(nir);
                p |= nir_opt_algebraic(nir);
                p |= nir_opt_cse(nir);
                p |= nir_opt_dead_cf(nir);
                p |= nir_opt_dce(nir);
                p |= nir_opt_idiv_const(nir, 32);
                if (!p) break;
            }
        }
        return;
    }

    // 反射模式：收集非 const 32-bit 除法/取模的除数溯源只读 buffer 字段
    if (ws.hasDeviceBarrier || ws.hasUnknownWrite) return;

    struct SlotOff {
        uint32_t slot;
        uint32_t off;
        bool operator<(const SlotOff &o) const {
            return slot != o.slot ? slot < o.slot : off < o.off;
        }
    };
    std::vector<SlotOff> found;
    auto collectDivSources = [&](nir_def *root) {
        struct Node { nir_def *d; uint32_t comp; int depth; };
        std::vector<Node> q;
        std::unordered_set<const nir_def *> vis;
        q.push_back({root, 0u, 0});
        for (size_t qi = 0; qi < q.size() && qi < 64u; ++qi) {
            Node cur = q[qi];
            if (!cur.d || cur.depth > 8 || cur.d->bit_size != 32u) continue;
            if (!vis.insert(cur.d).second) continue;
            const nir_instr *ins = nir_def_instr(cur.d);
            if (!ins) continue;
            if (ins->type == nir_instr_type_intrinsic) {
                const auto *intr = nir_instr_as_intrinsic(ins);
                if (isAnyGlobalLoad(intr->intrinsic)) {
                    uint32_t slot = 0, baseOff = 0;
                    if (extractRecordBufferSlot(intr->src[0].ssa, stage.arguments, slot) && slot < 31u &&
                        (ws.writtenSlots & (1u << slot)) == 0u) {
                        if (isGlobalLoadOffset(intr->intrinsic)) {
                            if (computeGlobalOffsetBytes(intr, baseOff)) {
                                const uint32_t off = baseOff + cur.comp * 4u;
                                if (off <= 4092u) found.push_back({slot, off});
                            }
                        } else {
                            // 尝试从 load_global 的 addr = base + constOff 提取偏移
                            nir_def *addr = intr->src[0].ssa;
                            nir_instr *ains = nir_def_instr(addr);
                            uint64_t constOff = 0;
                            if (ains && ains->type == nir_instr_type_alu && nir_instr_as_alu(ains)->op == nir_op_iadd) {
                                const auto *alu = nir_instr_as_alu(ains);
                                if (nir_src_is_const(alu->src[1].src)) constOff = nir_src_as_uint(alu->src[1].src);
                                else if (nir_src_is_const(alu->src[0].src)) constOff = nir_src_as_uint(alu->src[0].src);
                            }
                            if (constOff <= 4092ULL) {
                                const uint32_t off = uint32_t(constOff) + cur.comp * 4u;
                                if (off <= 4092u) found.push_back({slot, off});
                            }
                        }
                    }
                }
            } else if (ins->type == nir_instr_type_alu) {
                const auto *alu = nir_instr_as_alu(ins);
                switch (alu->op) {
                case nir_op_mov:
                case nir_op_iabs:
                case nir_op_ineg:
                case nir_op_iadd:
                case nir_op_isub:
                case nir_op_imul:
                case nir_op_ishl:
                case nir_op_ishr:
                case nir_op_ushr:
                case nir_op_iand:
                case nir_op_ior:
                case nir_op_ixor:
                case nir_op_u2u32:
                case nir_op_i2i32:
                case nir_op_imul24:
                case nir_op_umul24:
                case nir_op_b2i32:
                case nir_op_vec2:
                case nir_op_vec3:
                case nir_op_vec4:
                case nir_op_umin:
                case nir_op_umax:
                case nir_op_imin:
                case nir_op_imax:
                case nir_op_idiv:
                case nir_op_udiv:
                case nir_op_irem:
                case nir_op_imod:
                case nir_op_umod:
                case nir_op_bcsel: {
                    const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                    for (unsigned s = 0; s < nsrc; ++s) {
                        const uint32_t sc = alu->src[s].swizzle[cur.comp] < 4u ? alu->src[s].swizzle[cur.comp] : 0u;
                        q.push_back({alu->src[s].src.ssa, sc, cur.depth + 1});
                    }
                    break;
                }
                default:
                    break;
                }
            } else if (ins->type == nir_instr_type_phi) {
                const auto *phi = nir_instr_as_phi(ins);
                nir_foreach_phi_src(psrc, phi) {
                    q.push_back({psrc->src.ssa, cur.comp, cur.depth + 1});
                }
            }
        }
    };

    nir_foreach_function_impl(impl, nir) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                const auto *alu = nir_instr_as_alu(instr);
                if (alu->op != nir_op_idiv && alu->op != nir_op_irem && alu->op != nir_op_imod &&
                    alu->op != nir_op_udiv && alu->op != nir_op_umod) continue;
                if (alu->def.bit_size != 32u || nir_src_is_const(alu->src[1].src)) continue;
                collectDivSources(alu->src[1].src.ssa);
            }
        }
    }

    if (found.empty()) return;
    std::sort(found.begin(), found.end());
    struct Ranked { uint32_t slot, off, hits; };
    std::vector<Ranked> ranked;
    for (const auto &item : found) {
        if (!ranked.empty() && ranked.back().slot == item.slot && ranked.back().off == item.off)
            ranked.back().hits++;
        else
            ranked.push_back({item.slot, item.off, 1u});
    }
    if (ranked.size() > shader::maxDivSpecs) {
        std::sort(ranked.begin(), ranked.end(), [](const Ranked &a, const Ranked &b) {
            if (a.hits != b.hits) return a.hits > b.hits;
            return a.slot != b.slot ? a.slot < b.slot : a.off < b.off;
        });
        ranked.resize(shader::maxDivSpecs);
        std::sort(ranked.begin(), ranked.end(), [](const Ranked &a, const Ranked &b) {
            return a.slot != b.slot ? a.slot < b.slot : a.off < b.off;
        });
    }
    stage.divParamCount = uint8_t(ranked.size());
    for (uint32_t i = 0; i < ranked.size(); ++i) {
        stage.divParams[i] = {uint16_t(ranked[i].off), uint8_t(ranked[i].slot), 1u};
    }
}

// 仅允许确定无符号非负的 32-bit 偏移，拒绝 i2i64 / ishr 有符号扩展与大步长乘法截断。
bool extractDelta32Rec(nir_builder &b, nir_def *delta, bool emit, unsigned depth, nir_def *&outOff32) {
    if (!delta || depth > 8u || delta->bit_size != 64u || delta->num_components != 1u) return false;
    nir_instr *ins = nir_def_instr(delta);
    if (!ins) return false;
    if (ins->type == nir_instr_type_load_const) {
        const uint64_t c = nir_instr_as_load_const(ins)->value[0].u64;
        if (c > 0x7FFFFFFFULL) return false;
        if (emit) outOff32 = nir_imm_int(&b, uint32_t(c));
        return true;
    }
    if (ins->type != nir_instr_type_alu) return false;
    const auto *alu = nir_instr_as_alu(ins);
    if (alu->op == nir_op_mov) {
        return extractDelta32Rec(b, alu->src[0].src.ssa, emit, depth + 1u, outOff32);
    }
    if (alu->op == nir_op_u2u64) {
        nir_def *s = alu->src[0].src.ssa;
        if ((s->bit_size == 32u || s->bit_size == 16u || s->bit_size == 8u) && s->num_components == 1u) {
            if (emit) outOff32 = s->bit_size == 32u ? s : nir_u2u32(&b, s);
            return true;
        }
        return false;
    }
    if (alu->op == nir_op_pack_64_2x32_split) {
        const ScalarRef loRef = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
        const ScalarRef hiRef = chaseScalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
        if (loRef.def && hiRef.def && loRef.def->bit_size == 32u &&
            nir_def_instr(hiRef.def)->type == nir_instr_type_load_const &&
            nir_instr_as_load_const(nir_def_instr(hiRef.def))->value[hiRef.comp].u32 == 0u) {
            if (emit) outOff32 = loRef.def->num_components == 1u ? loRef.def : nir_channel(&b, loRef.def, loRef.comp);
            return true;
        }
        return false;
    }
    if (alu->op == nir_op_pack_64_2x32) {
        const ScalarRef loRef = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
        const ScalarRef hiRef = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[1]);
        if (loRef.def && hiRef.def && loRef.def->bit_size == 32u &&
            nir_def_instr(hiRef.def)->type == nir_instr_type_load_const &&
            nir_instr_as_load_const(nir_def_instr(hiRef.def))->value[hiRef.comp].u32 == 0u) {
            if (emit) outOff32 = loRef.def->num_components == 1u ? loRef.def : nir_channel(&b, loRef.def, loRef.comp);
            return true;
        }
        return false;
    }
    if (alu->op == nir_op_ishl) {
        if (!nir_src_is_const(alu->src[1].src)) return false;
        const uint64_t shift = nir_src_as_uint(alu->src[1].src);
        if (shift > 4u) return false;
        nir_def *lhs32 = nullptr;
        if (!extractDelta32Rec(b, alu->src[0].src.ssa, emit, depth + 1u, lhs32)) return false;
        if (emit) outOff32 = shift == 0u ? lhs32 : nir_ishl_imm(&b, lhs32, uint32_t(shift));
        return true;
    }
    if (alu->op == nir_op_iadd || alu->op == nir_op_ior) {
        nir_def *a32 = nullptr;
        nir_def *b32 = nullptr;
        if (!extractDelta32Rec(b, alu->src[0].src.ssa, emit, depth + 1u, a32)) return false;
        if (!extractDelta32Rec(b, alu->src[1].src.ssa, emit, depth + 1u, b32)) return false;
        if (emit) outOff32 = alu->op == nir_op_iadd ? nir_iadd(&b, a32, b32) : nir_ior(&b, a32, b32);
        return true;
    }
    if (alu->op == nir_op_imul) {
        nir_def *a = alu->src[0].src.ssa, *c = alu->src[1].src.ssa;
        nir_def *var = nullptr;
        uint64_t stride = 0;
        if (nir_src_is_const(alu->src[1].src)) {
            stride = nir_src_as_uint(alu->src[1].src);
            var = a;
        } else if (nir_src_is_const(alu->src[0].src)) {
            stride = nir_src_as_uint(alu->src[0].src);
            var = c;
        }
        if (var && stride >= 1u && stride <= 256ULL) {
            nir_def *var32 = nullptr;
            if (!extractDelta32Rec(b, var, emit, depth + 1u, var32)) return false;
            if (emit) outOff32 = stride == 1u ? var32 : nir_imul_imm(&b, var32, uint32_t(stride));
            return true;
        }
        return false;
    }
    return false;
}

// 1.5 将确定只读且所有派生地址均能安全降级为 32-bit 偏移的 buffer slot 提升为 bindless load_ssbo（走 TPL1 L1 isam.v）
bool promoteReadOnlyBuffersToIsam(nir_shader *nir, const shader::CompileKey &key, shader::CompiledStage &stage) {
    if (optDisabled(key, shader::optDisableRoSsboIsam, "TURNIP_DISABLE_RO_SSBO_ISAM")) return false;
    if (nir->info.stage != MESA_SHADER_COMPUTE || key.samples != 0u || stage.imageblockBytes != 0u || stage.readsAttachments != 0u || stage.writesAttachments != 0u || stage.arguments.buffersApart) return false;
    const WriteSummary ws = scanBufferWrites(nir, stage.arguments);
    if (ws.hasUnknownWrite) {
        stage.arguments.writtenBuffers |= ws.writtenSlots;
        return false;
    }
    stage.arguments.writtenBuffers = ws.writtenSlots;

    auto extractDelta32 = [](nir_builder &b, nir_def *delta, bool emit, nir_def *&outOff32) -> bool {
        return extractDelta32Rec(b, delta, emit, 0u, outOff32);
    };

    struct RecordLoadRec {
        nir_intrinsic_instr *intr;
        uint32_t off;
        uint32_t readBytes;
    };
    std::vector<RecordLoadRec> allRecordLoads;
    nir_foreach_function_impl(impl, nir) {
        nir_foreach_block(blk, impl) {
            nir_foreach_instr(ins, blk) {
                if (ins->type != nir_instr_type_intrinsic) continue;
                auto *intr = nir_instr_as_intrinsic(ins);
                if (!isAnyGlobalLoad(intr->intrinsic)) continue;
                uint64_t addrOff = 0;
                if (!matchRecordAddrPlusOffset(intr->src[0].ssa, addrOff)) continue;
                uint32_t off = 0;
                if (!matchRecordLoadByteOffset(intr, off)) return false;
                const uint32_t readBytes = intr->def.num_components * (intr->def.bit_size / 8u);
                allRecordLoads.push_back({intr, off, readBytes});
            }
        }
    }

    struct RecordLoadInfo {
        nir_def *basePtr;              // 64-bit pointer def
        nir_intrinsic_instr *recLoad;  // 原始读取 record 槽位的指令
        bool isVec2x32;
        uint8_t loComp;                // 当 isVec2x32==true 时低 32 位在 recLoad 中的分量索引 (0..2)
    };

    struct TermLoad {
        nir_intrinsic_instr *intr;
        std::vector<nir_def *> deltas;  // 沿指针链累加的 64-bit delta 表达式
    };

    bool anyPromoted = false;
    uint32_t candidateMask = stage.arguments.buffers & ~ws.writtenSlots & ~key.noIsamBuffers;
    while (candidateMask) {
        const uint32_t slot = uint32_t(__builtin_ctz(candidateMask));
        candidateMask &= candidateMask - 1u;
        if (slot >= 31u) continue;
        const uint32_t recOff = stage.arguments.bufferOffset(slot);

        // 全覆盖校验：支持 64-bit 标量与 32-bit vec2/vec3/vec4 合并读取（如 mov.xy/mov.zw 切片）
        bool slotSafe = true;
        std::vector<RecordLoadInfo> bases;
        for (const auto &rec : allRecordLoads) {
            const uint64_t recEnd = uint64_t(rec.off) + rec.readBytes;
            if (rec.off >= recOff + 8u || recEnd <= recOff) continue;
            if (rec.intr->def.bit_size == 64u && rec.intr->def.num_components == 1u) {
                if (rec.off != recOff || rec.readBytes != 8u) { slotSafe = false; break; }
                bases.push_back({&rec.intr->def, rec.intr, false, 0});
                continue;
            }
            if (rec.intr->def.bit_size == 32u && rec.off <= recOff && recEnd >= recOff + 8u &&
                ((recOff - rec.off) % 4u) == 0u) {
                const uint32_t loComp = (recOff - rec.off) / 4u;
                const uint32_t hiComp = loComp + 1u;
                if (hiComp >= rec.intr->def.num_components) { slotSafe = false; break; }
                // 沿 mov / vec* 追踪所有引用了 loComp 或 hiComp 的下游使用；
                // 必须全部汇聚到 pack_64_2x32(loComp, hiComp) 或 pack_64_2x32_split(loComp, hiComp)。
                struct SliceNode { nir_def *def; uint8_t c0, c1; }; // c0/c1 = which component carries lo/hi (255=absent)
                std::vector<SliceNode> sq;
                sq.push_back({&rec.intr->def, uint8_t(loComp), uint8_t(hiComp)});
                std::unordered_set<const nir_def *> svis;
                svis.insert(&rec.intr->def);
                bool foundPack = false;
                for (size_t si = 0; si < sq.size() && slotSafe; ++si) {
                    const SliceNode curS = sq[si];
                    nir_foreach_use_including_if(u, curS.def) {
                        if (nir_src_is_if(u)) { slotSafe = false; break; }
                        nir_instr *ui = nir_src_use_instr(u);
                        if (!ui || ui->type != nir_instr_type_alu) { slotSafe = false; break; }
                        auto *alu = nir_instr_as_alu(ui);
                        if (alu->op == nir_op_pack_64_2x32 && u == &alu->src[0].src) {
                            const unsigned s0 = alu->src[0].swizzle[0];
                            const unsigned s1 = alu->src[0].swizzle[1];
                            if (s0 == curS.c0 && s1 == curS.c1) {
                                bases.push_back({&alu->def, rec.intr, true, uint8_t(loComp)});
                                foundPack = true;
                                continue;
                            }
                            if (s0 != curS.c0 && s0 != curS.c1 && s1 != curS.c0 && s1 != curS.c1)
                                continue; // 引用的是同一 vec4 中的其他槽位，安全忽略
                            slotSafe = false;
                            break;
                        }
                        if (alu->op == nir_op_pack_64_2x32_split) {
                            const unsigned uIdx = (u == &alu->src[0].src) ? 0u : 1u;
                            const unsigned swz = alu->src[uIdx].swizzle[0];
                            if (swz != curS.c0 && swz != curS.c1) continue; // 无关槽位
                            const ScalarRef pLo = chaseScalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
                            const ScalarRef pHi = chaseScalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
                            if (pLo.def == &rec.intr->def && pLo.comp == loComp &&
                                pHi.def == &rec.intr->def && pHi.comp == hiComp) {
                                bases.push_back({&alu->def, rec.intr, true, uint8_t(loComp)});
                                foundPack = true;
                                continue;
                            }
                            slotSafe = false;
                            break;
                        }
                        if (alu->op == nir_op_mov && u == &alu->src[0].src) {
                            uint8_t nc0 = 255, nc1 = 255;
                            bool badHalf = false;
                            for (unsigned k = 0; k < alu->def.num_components; ++k) {
                                const unsigned sk = alu->src[0].swizzle[k];
                                if (sk == curS.c0) { if (nc0 != 255) badHalf = true; nc0 = uint8_t(k); }
                                if (sk == curS.c1) { if (nc1 != 255) badHalf = true; nc1 = uint8_t(k); }
                            }
                            if (nc0 == 255 && nc1 == 255) continue; // 无关分量切片
                            if (badHalf) { slotSafe = false; break; }
                            if (svis.insert(&alu->def).second) sq.push_back({&alu->def, nc0, nc1});
                            continue;
                        }
                        if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
                            uint8_t nc0 = 255, nc1 = 255;
                            const unsigned ni = nir_op_infos[alu->op].num_inputs;
                            for (unsigned k = 0; k < ni; ++k) {
                                if (&alu->src[k].src != u) continue;
                                const unsigned sk = alu->src[k].swizzle[0];
                                if (sk == curS.c0) nc0 = uint8_t(k);
                                if (sk == curS.c1) nc1 = uint8_t(k);
                            }
                            if (nc0 == 255 && nc1 == 255) continue;
                            if (svis.insert(&alu->def).second) sq.push_back({&alu->def, nc0, nc1});
                            continue;
                        }
                        slotSafe = false;
                        break;
                    }
                }
                if (!slotSafe || !foundPack) { slotSafe = false; break; }
                continue;
            }
            slotSafe = false;
            break;
        }
        if (!slotSafe || bases.empty()) continue;

        // 对全部 basePtr 做传递 use 安全性验证
        std::vector<std::pair<RecordLoadInfo, std::vector<TermLoad>>> plan;
        for (const auto &base : bases) {
            struct Work {
                nir_def *ptr;
                std::vector<nir_def *> deltas;
            };
            std::vector<Work> q;
            std::vector<TermLoad> terms;
            std::unordered_set<const nir_def *> visited;
            q.push_back({base.basePtr, {}});
            visited.insert(base.basePtr);

            nir_builder dummy{};
            for (size_t qi = 0; qi < q.size() && slotSafe; ++qi) {
                if (q.size() > 128u || terms.size() > 128u) {
                    slotSafe = false;
                    break;
                }
                const Work cur = q[qi];
                nir_foreach_use_including_if(u, cur.ptr) {
                    if (nir_src_is_if(u)) { slotSafe = false; break; }
                    nir_instr *uinc = nir_src_use_instr(u);
                    if (!uinc) { slotSafe = false; break; }
                    if (uinc->type == nir_instr_type_alu) {
                        auto *ualu = nir_instr_as_alu(uinc);
                        if (ualu->op == nir_op_mov && ualu->def.bit_size == 64u && ualu->def.num_components == 1u) {
                            if (visited.insert(&ualu->def).second) q.push_back({&ualu->def, cur.deltas});
                            continue;
                        }
                        if (ualu->op == nir_op_iadd && ualu->def.bit_size == 64u && ualu->def.num_components == 1u) {
                            nir_def *delta = nullptr;
                            if (ualu->src[0].src.ssa == cur.ptr && ualu->src[1].src.ssa != cur.ptr) delta = ualu->src[1].src.ssa;
                            else if (ualu->src[1].src.ssa == cur.ptr && ualu->src[0].src.ssa != cur.ptr) delta = ualu->src[0].src.ssa;
                            nir_def *tmpOff = nullptr;
                            if (!delta || !extractDelta32(dummy, delta, false, tmpOff)) {
                                slotSafe = false;
                                break;
                            }
                            if (visited.insert(&ualu->def).second) {
                                auto nd = cur.deltas;
                                nd.push_back(delta);
                                q.push_back({&ualu->def, std::move(nd)});
                            }
                            continue;
                        }
                        slotSafe = false;
                        break;
                    }
                    if (uinc->type == nir_instr_type_intrinsic) {
                        auto *uintr = nir_instr_as_intrinsic(uinc);
                        if ((isAnyGlobalLoad(uintr->intrinsic)) &&
                            u == &uintr->src[0]) {
                            const unsigned bs = uintr->def.bit_size;
                            const unsigned nc = uintr->def.num_components;
                            const unsigned alignBytes = bs / 8u;
                            if ((bs != 16u && bs != 32u) || nc < 1u || nc > 4u ||
                                (nir_intrinsic_access(uintr) & ACCESS_VOLATILE) != 0 ||
                                nir_intrinsic_align_mul(uintr) < alignBytes ||
                                (nir_intrinsic_align_offset(uintr) % alignBytes) != 0u) {
                                slotSafe = false;
                                break;
                            }
                            if (isGlobalLoadOffset(uintr->intrinsic)) {
                                const uint32_t shift = nir_intrinsic_offset_shift(uintr);
                                const int baseVal = nir_intrinsic_base(uintr);
                                if (shift > 4u || baseVal < 0 || uint64_t(baseVal) > 0x7FFFFFFFULL ||
                                    !uintr->src[1].ssa || uintr->src[1].ssa->bit_size != 32u) {
                                    slotSafe = false;
                                    break;
                                }
                            }
                            terms.push_back({uintr, cur.deltas});
                            continue;
                        }
                    }
                    slotSafe = false;
                    break;
                }
            }
            if (!slotSafe || terms.empty()) {
                slotSafe = false;
                break;
            }
            plan.push_back({base, std::move(terms)});
        }
        if (!slotSafe || plan.empty()) continue;

        // 执行改写：record 槽位低 32 位为 heapSlot，高 32 位为 baseDwordOff
        stage.arguments.isamBuffers |= (1u << slot);
        std::unordered_set<const nir_instr *> removedTerms;
        std::unordered_set<const nir_def *> seenBaseDefs;
        for (auto &item : plan) {
            if (!seenBaseDefs.insert(item.first.basePtr).second) continue;
            nir_function_impl *impl = nir_cf_node_get_function(&item.first.recLoad->instr.block->cf_node);
            nir_builder b = nir_builder_at(nir_after_instr(&item.first.recLoad->instr));
            nir_def *heapSlot = nullptr;
            nir_def *baseDwordOff = nullptr;
            if (item.first.isVec2x32) {
                heapSlot = nir_channel(&b, &item.first.recLoad->def, item.first.loComp);
                baseDwordOff = nir_channel(&b, &item.first.recLoad->def, item.first.loComp + 1u);
            } else {
                heapSlot = nir_unpack_64_2x32_split_x(&b, &item.first.recLoad->def);
                baseDwordOff = nir_unpack_64_2x32_split_y(&b, &item.first.recLoad->def);
            }
            // 显式左移 2 位还原字节基址，供 ir3_nir_lower_io_offsets 证明 4B 对齐并消除 >> 2
            nir_def *baseByteOff = nir_ishl_imm(&b, baseDwordOff, 2);
            nir_def *ssboRef = nir_vec2(&b, nir_imm_int(&b, 0), heapSlot);

            for (auto &term : item.second) {
                auto *intr = term.intr;
                if (!removedTerms.insert(&intr->instr).second) continue;
                b.cursor = nir_before_instr(&intr->instr);
                nir_def *totalOff = baseByteOff;
                for (nir_def *delta : term.deltas) {
                    nir_def *d32 = nullptr;
                    (void)extractDelta32(b, delta, true, d32);
                    if (d32) totalOff = nir_iadd(&b, totalOff, d32);
                }
                if (isGlobalLoadOffset(intr->intrinsic)) {
                    const uint32_t shift = nir_intrinsic_offset_shift(intr);
                    const uint32_t baseImm = uint32_t(nir_intrinsic_base(intr));
                    nir_def *idxOff = intr->src[1].ssa;
                    if (nir_src_is_const(intr->src[1])) {
                        const uint64_t imm = (uint64_t(baseImm) + nir_src_as_uint(intr->src[1])) << shift;
                        if (imm != 0u) totalOff = nir_iadd_imm(&b, totalOff, uint32_t(imm));
                    } else {
                        if (baseImm != 0u) idxOff = nir_iadd_imm(&b, idxOff, baseImm);
                        if (shift != 0u) idxOff = nir_ishl_imm(&b, idxOff, shift);
                        totalOff = nir_iadd(&b, totalOff, idxOff);
                    }
                }
                // 清除 ACCESS_COHERENT，确保 ir3 发出走 TPL1 L1 纹理缓存的 isam.v
                const auto acc = gl_access_qualifier((nir_intrinsic_access(intr) & ~ACCESS_COHERENT) | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
                nir_def *rep = nir_load_ssbo(&b, intr->def.num_components, intr->def.bit_size,
                                             ssboRef, totalOff,
                                             .access = acc,
                                             .align_mul = nir_intrinsic_align_mul(intr),
                                             .align_offset = nir_intrinsic_align_offset(intr));
                nir_def_instr(rep)->pass_flags = 1;
                nir_def_rewrite_uses(&intr->def, rep);
                nir_instr_remove(&intr->instr);
            }
            (void)nir_progress(true, impl, nir_metadata_none);
        }
        anyPromoted = true;
    }

    if (anyPromoted) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_dce(nir);
    }
    return anyPromoted;
}

// 2. 对确定只读的 global buffer load 标记 ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER（不盲加 ACCESS_CAN_SPECULATE）
void promoteReadOnlyGlobalLoads(nir_shader *nir, const shader::CompileKey &key, const shader::CompiledStage &stage) {
    if (optDisabled(key, shader::optDisableRoGlobal, "TURNIP_DISABLE_RO_GLOBAL")) return;
    if (stage.arguments.buffersApart) return;
    const WriteSummary ws = scanBufferWrites(nir, stage.arguments);
    if (ws.hasDeviceBarrier || ws.hasUnknownWrite) return;

    nir_foreach_function_impl(impl, nir) {
        bool implChanged = false;
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                auto *intr = nir_instr_as_intrinsic(instr);
                if (!isAnyGlobalLoad(intr->intrinsic)) continue;
                const auto acc = nir_intrinsic_access(intr);
                if ((acc & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) == (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER))
                    continue;
                uint32_t slot = 0;
                if (!extractRecordBufferSlot(intr->src[0].ssa, stage.arguments, slot) || slot >= 31u) continue;
                if ((ws.writtenSlots & (1u << slot)) != 0u) continue;
                nir_intrinsic_set_access(intr, gl_access_qualifier(acc | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
                implChanged = true;
            }
        }
        if (implChanged) (void)nir_progress(true, impl, nir_metadata_control_flow);
    }
}

// 3. 循环强度削减（将循环内 iv * stride 转为递增累加）
bool optLoopStrengthReduction(nir_shader *nir, const shader::CompileKey &key) {
    if (optDisabled(key, shader::optDisableLsr, "TURNIP_DISABLE_LSR")) return false;

    bool anyProgress = false;
    nir_foreach_function_impl(impl, nir) {
        for (int pass = 0; pass < 2; ++pass) {
            nir_metadata_require(impl, nir_metadata_dominance_lca);
            std::vector<nir_loop *> loops;
            collectLoopsInCfList(&impl->body, loops, false);
            bool passProgress = false;

            for (nir_loop *loop : loops) {
                nir_cf_node *prevCf = nir_cf_node_prev(&loop->cf_node);
                if (!prevCf || prevCf->type != nir_cf_node_block) continue;
                nir_block *preBlk = nir_cf_node_as_block(prevCf);
                nir_block *header = nir_loop_first_block(loop);
                if (!header) continue;

                struct CandMul {
                    nir_def *initDef;
                    nir_def *stepDef;
                    nir_def *backDef;
                    nir_block *backBlk;
                    nir_def *offDef;
                    nir_def *strideDef;
                    nir_alu_instr *mulAlu;
                };
                std::vector<CandMul> cands;

                nir_foreach_phi(phi, header) {
                    if (phi->def.bit_size != 32 || phi->def.num_components != 1) continue;
                    if (exec_list_length(&phi->srcs) != 2) continue;

                    nir_phi_src *initSrc = nullptr, *backSrc = nullptr;
                    nir_foreach_phi_src(ps, phi) {
                        if (ps->pred == preBlk) initSrc = ps;
                        else if (isBlockInLoop(ps->pred, loop)) backSrc = ps;
                    }
                    if (!initSrc || !backSrc || !initSrc->src.ssa || !backSrc->src.ssa) continue;
                    nir_def *backDef = backSrc->src.ssa;
                    nir_instr *backIns = nir_def_instr(backDef);
                    if (!backIns || backIns->type != nir_instr_type_alu) continue;
                    if (!nir_block_dominates(backIns->block, backSrc->pred)) continue;
                    nir_alu_instr *backAlu = nir_instr_as_alu(backIns);
                    if (backAlu->op != nir_op_iadd) continue;
                    if (backAlu->src[0].swizzle[0] != 0 || backAlu->src[1].swizzle[0] != 0) continue;

                    nir_def *stepDef = nullptr;
                    if (backAlu->src[0].src.ssa == &phi->def) stepDef = backAlu->src[1].src.ssa;
                    else if (backAlu->src[1].src.ssa == &phi->def) stepDef = backAlu->src[0].src.ssa;
                    if (!stepDef || !defStrictlyDominatesBlock(stepDef, preBlk)) continue;
                    if (!defStrictlyDominatesBlock(initSrc->src.ssa, preBlk)) continue;

                    auto tryCollectMul = [&](nir_alu_instr *mulAlu, nir_def *ivOrAdd, nir_def *offDef) {
                        if (mulAlu->op != nir_op_imul || mulAlu->def.bit_size != 32 ||
                            mulAlu->def.num_components != 1) return;
                        if (mulAlu->src[0].swizzle[0] != 0 || mulAlu->src[1].swizzle[0] != 0) return;
                        if (!isBlockInLoop(mulAlu->instr.block, loop)) return;
                        nir_def *stride = nullptr;
                        if (mulAlu->src[0].src.ssa == ivOrAdd) stride = mulAlu->src[1].src.ssa;
                        else if (mulAlu->src[1].src.ssa == ivOrAdd) stride = mulAlu->src[0].src.ssa;
                        if (!stride || !defStrictlyDominatesBlock(stride, preBlk)) return;
                        if (nir_def_instr(stride)->type == nir_instr_type_load_const) {
                            const uint32_t sc = nir_instr_as_load_const(nir_def_instr(stride))->value[0].u32;
                            if (sc == 0u || (sc & (sc - 1u)) == 0u) return;
                        }
                        if (!allUsesInsideLoop(&mulAlu->def, loop)) return;
                        cands.push_back({initSrc->src.ssa, stepDef, backDef, backSrc->pred, offDef, stride, mulAlu});
                    };

                    nir_foreach_use(u, &phi->def) {
                        if (nir_src_is_if(u)) continue;
                        nir_instr *uins = nir_src_use_instr(u);
                        if (!uins || uins->type != nir_instr_type_alu) continue;
                        nir_alu_instr *ualu = nir_instr_as_alu(uins);
                        if (ualu->op == nir_op_imul) {
                            tryCollectMul(ualu, &phi->def, nullptr);
                        } else if (ualu->op == nir_op_iadd && ualu != backAlu &&
                                   ualu->def.bit_size == 32 && ualu->def.num_components == 1 &&
                                   ualu->src[0].swizzle[0] == 0 && ualu->src[1].swizzle[0] == 0 &&
                                   isBlockInLoop(ualu->instr.block, loop)) {
                            nir_def *off = ualu->src[0].src.ssa == &phi->def ? ualu->src[1].src.ssa : ualu->src[0].src.ssa;
                            if (off && defStrictlyDominatesBlock(off, preBlk)) {
                                nir_foreach_use(u2, &ualu->def) {
                                    if (nir_src_is_if(u2)) continue;
                                    nir_instr *u2ins = nir_src_use_instr(u2);
                                    if (u2ins && u2ins->type == nir_instr_type_alu)
                                        tryCollectMul(nir_instr_as_alu(u2ins), &ualu->def, off);
                                }
                            }
                        }
                    }
                }

                if (cands.empty()) continue;
                nir_builder b = nir_builder_create(impl);
                for (const CandMul &c : cands) {
                    if (list_is_empty(&c.mulAlu->def.uses)) continue;
                    b.cursor = nir_after_block_before_jump(preBlk);
                    nir_def *base = c.offDef ? nir_iadd(&b, c.initDef, c.offDef) : c.initDef;
                    nir_def *accInit = nir_imul(&b, base, c.strideDef);
                    nir_def *accStep = nir_imul(&b, c.stepDef, c.strideDef);

                    nir_phi_instr *accPhi = nir_phi_instr_create(nir);
                    nir_def_init(&accPhi->instr, &accPhi->def, 1, 32);
                    nir_phi_instr_add_src(accPhi, preBlk, accInit);
                    b.cursor = nir_after_instr(nir_def_instr(c.backDef));
                    nir_def *accNext = nir_iadd(&b, &accPhi->def, accStep);
                    nir_phi_instr_add_src(accPhi, c.backBlk, accNext);
                    b.cursor = nir_before_block(header);
                    nir_builder_instr_insert(&b, &accPhi->instr);

                    nir_def_rewrite_uses(&c.mulAlu->def, &accPhi->def);
                    passProgress = true;
                }
            }
            if (!passProgress) break;
            anyProgress = true;
            nir_opt_copy_prop(nir);
            nir_opt_constant_folding(nir);
            nir_opt_algebraic(nir);
            nir_opt_dce(nir);
            nir_opt_cse(nir);
        }
    }
    return anyProgress;
}

bool cfListHasOnlySimpleAluOrConst(nir_block *blk) {
    nir_foreach_instr(instr, blk) {
        if (instr->type == nir_instr_type_phi ||
            instr->type == nir_instr_type_load_const ||
            instr->type == nir_instr_type_undef ||
            instr->type == nir_instr_type_alu) {
            continue;
        }
        return false;
    }
    return true;
}

// 4. 安全扁平化循环内单块 `if (x != 0)` 守卫（仅允许纯 ALU/const 或已证实 ACCESS_CAN_SPECULATE 的只读访存，避免越界 fault）
bool optFlattenRoIneGuardInLoops(nir_shader *nir, const shader::CompileKey &key, const shader::CompiledStage &stage) {
    if (optDisabled(key, shader::optDisableFlattenRoIf, "TURNIP_DISABLE_FLATTEN_RO_IF")) return false;
    if (nir->info.stage != MESA_SHADER_COMPUTE || stage.arguments.buffersApart) return false;

    const WriteSummary ws = scanBufferWrites(nir, stage.arguments);
    if (ws.hasUnknownWrite) return false;

    std::function<bool(struct exec_list *)> hasDeviceBarrier = [&](struct exec_list *lst) -> bool {
        foreach_list_typed(nir_cf_node, node, node, lst) {
            if (node->type == nir_cf_node_block) {
                nir_foreach_instr(ins, nir_cf_node_as_block(node)) {
                    if (ins->type == nir_instr_type_intrinsic) {
                        const auto *intr = nir_instr_as_intrinsic(ins);
                        if (intr->intrinsic == nir_intrinsic_barrier &&
                            (nir_intrinsic_memory_modes(intr) & (nir_var_mem_ssbo | nir_var_mem_global))) {
                            return true;
                        }
                    }
                }
            } else if (node->type == nir_cf_node_if) {
                nir_if *nif = nir_cf_node_as_if(node);
                if (hasDeviceBarrier(&nif->then_list) || hasDeviceBarrier(&nif->else_list)) return true;
            } else if (node->type == nir_cf_node_loop) {
                if (hasDeviceBarrier(&nir_cf_node_as_loop(node)->body)) return true;
            }
        }
        return false;
    };

    auto isIneGuard = [](nir_def *condSsa, bool bodyIsThen) -> bool {
        bool negated = false;
        nir_def *cur = condSsa;
        for (int depth = 0; depth < 4 && cur; ++depth) {
            nir_instr *ci = nir_def_instr(cur);
            if (!ci || ci->type != nir_instr_type_alu) return false;
            const auto *calu = nir_instr_as_alu(ci);
            if (calu->op == nir_op_inot && calu->src[0].swizzle[0] == 0) {
                negated = !negated;
                cur = calu->src[0].src.ssa;
                continue;
            }
            if (calu->op == nir_op_ine) return bodyIsThen != negated;
            if (calu->op == nir_op_ieq) return bodyIsThen == negated;
            return false;
        }
        return false;
    };

    bool anyProgress = false;
    nir_foreach_function_impl(impl, nir) {
        std::vector<nir_loop *> loops;
        collectLoopsInCfList(&impl->body, loops, true);
        if (loops.empty()) continue;

        bool implChanged = false;
        nir_builder b = nir_builder_create(impl);

        for (nir_loop *loop : loops) {
            if (hasDeviceBarrier(&loop->body)) continue;
            std::vector<nir_if *> candidateIfs;
            foreach_list_typed(nir_cf_node, node, node, &loop->body) {
                if (node->type == nir_cf_node_if) candidateIfs.push_back(nir_cf_node_as_if(node));
            }
            for (nir_if *nif : candidateIfs) {
                if (exec_list_length(&nif->then_list) != 1 || exec_list_length(&nif->else_list) != 1) continue;
                nir_cf_node *tn = exec_node_data(nir_cf_node, exec_list_get_head(&nif->then_list), node);
                nir_cf_node *en = exec_node_data(nir_cf_node, exec_list_get_head(&nif->else_list), node);
                if (!tn || tn->type != nir_cf_node_block || !en || en->type != nir_cf_node_block) continue;
                nir_block *tb = nir_cf_node_as_block(tn);
                nir_block *eb = nir_cf_node_as_block(en);
                const bool tEmpty = exec_list_is_empty(&tb->instr_list);
                const bool eEmpty = exec_list_is_empty(&eb->instr_list);
                if (tEmpty == eEmpty) continue;

                const bool bodyIsThen = eEmpty;
                nir_block *bodyBlk = bodyIsThen ? tb : eb;
                nir_block *emptyBlk = bodyIsThen ? eb : tb;
                if (!isIneGuard(nif->condition.ssa, bodyIsThen)) continue;

                bool bodyOk = true;
                unsigned loads = 0, nonconstInstrs = 0;
                nir_foreach_instr(ins, bodyBlk) {
                    if (ins->type == nir_instr_type_jump || ins->type == nir_instr_type_call ||
                        ins->type == nir_instr_type_tex || ins->type == nir_instr_type_phi) {
                        bodyOk = false;
                        break;
                    }
                    if (ins->type == nir_instr_type_intrinsic) {
                        const auto *intr = nir_instr_as_intrinsic(ins);
                        if (isAnyGlobalLoad(intr->intrinsic)) {
                            const auto acc = nir_intrinsic_access(intr);
                            uint32_t slot = 0;
                            if (!(acc & ACCESS_CAN_SPECULATE) ||
                                !extractRecordBufferSlot(intr->src[0].ssa, stage.arguments, slot) ||
                                slot >= 31u || (ws.writtenSlots & (1u << slot)) != 0u) {
                                bodyOk = false;
                                break;
                            }
                            ++loads;
                        } else if (intr->intrinsic == nir_intrinsic_load_ssbo &&
                                   (nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE) != 0) {
                            ++loads;
                        } else if (intr->intrinsic != nir_intrinsic_load_ubo &&
                                   intr->intrinsic != nir_intrinsic_load_push_constant) {
                            bodyOk = false;
                            break;
                        }
                    }
                    if (ins->type != nir_instr_type_load_const && ins->type != nir_instr_type_undef)
                        ++nonconstInstrs;
                }
                if (!bodyOk || loads == 0u || loads > 2u || nonconstInstrs < 1u || nonconstInstrs > 32u) continue;

                nir_cf_node *nextCf = nir_cf_node_next(&nif->cf_node);
                if (!nextCf || nextCf->type != nir_cf_node_block) continue;
                nir_block *afterBlk = nir_cf_node_as_block(nextCf);

                bool phisOk = true;
                nir_foreach_phi(phi, afterBlk) {
                    if (exec_list_length(&phi->srcs) != 2) { phisOk = false; break; }
                    bool hasBody = false, hasEmpty = false;
                    nir_foreach_phi_src(ps, phi) {
                        if (ps->pred == bodyBlk) hasBody = true;
                        else if (ps->pred == emptyBlk) hasEmpty = true;
                    }
                    if (!hasBody || !hasEmpty) { phisOk = false; break; }
                }
                if (!phisOk) continue;

                nir_def *condSsa = nif->condition.ssa;
                nir_foreach_instr_safe(ins, bodyBlk) {
                    nir_instr_move(nir_before_cf_node(&nif->cf_node), ins);
                }
                nir_foreach_phi_safe(phi, afterBlk) {
                    nir_def *vBody = nullptr, *vEmpty = nullptr;
                    nir_foreach_phi_src(ps, phi) {
                        if (ps->pred == bodyBlk) vBody = ps->src.ssa;
                        else if (ps->pred == emptyBlk) vEmpty = ps->src.ssa;
                    }
                    b.cursor = nir_before_cf_node(&nif->cf_node);
                    nir_def *sel = nir_bcsel(&b, condSsa, bodyIsThen ? vBody : vEmpty, bodyIsThen ? vEmpty : vBody);
                    nir_def_rewrite_uses(&phi->def, sel);
                    nir_instr_remove(&phi->instr);
                }
                nir_cf_node_remove(&nif->cf_node);
                implChanged = true;
                anyProgress = true;
            }
        }
        if (implChanged) (void)nir_progress(true, impl, nir_metadata_none);
    }
    return anyProgress;
}

bool checkUnrollLoopSafety(nir_loop *loop, nir_if *&outExitIf, bool &outBreakInThen, bool &outBottomTested) {
    outExitIf = nullptr;
    outBreakInThen = false;
    outBottomTested = false;

    unsigned instrCnt = 0, loadCnt = 0;
    std::vector<nir_if *> topExits;

    std::function<bool(struct exec_list *, bool)> inspect = [&](struct exec_list *lst, bool topLevel) -> bool {
        foreach_list_typed(nir_cf_node, node, node, lst) {
            if (node->type == nir_cf_node_loop) return false;
            if (node->type == nir_cf_node_if) {
                nir_if *nif = nir_cf_node_as_if(node);
                auto isSingleBreak = [](struct exec_list *bl) -> bool {
                    if (exec_list_length(bl) != 1) return false;
                    nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head(bl), node);
                    if (n->type != nir_cf_node_block) return false;
                    nir_block *b = nir_cf_node_as_block(n);
                    nir_instr *first = nir_block_first_instr(b);
                    nir_instr *last = nir_block_last_instr(b);
                    return first && first == last && first->type == nir_instr_type_jump &&
                           nir_instr_as_jump(first)->type == nir_jump_break;
                };
                auto isEmpty = [](struct exec_list *el) -> bool {
                    if (exec_list_length(el) != 1) return false;
                    nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head(el), node);
                    return n->type == nir_cf_node_block && exec_list_is_empty(&nir_cf_node_as_block(n)->instr_list);
                };
                if (topLevel && isSingleBreak(&nif->then_list) && isEmpty(&nif->else_list)) {
                    topExits.push_back(nif);
                    outBreakInThen = true;
                    continue;
                }
                if (topLevel && isSingleBreak(&nif->else_list) && isEmpty(&nif->then_list)) {
                    topExits.push_back(nif);
                    outBreakInThen = false;
                    continue;
                }
                return false;  // gate_ro_noif: 不展开含内层 if 的循环
            }
            nir_foreach_instr(ins, nir_cf_node_as_block(node)) {
                if (ins->type == nir_instr_type_jump || ins->type == nir_instr_type_call) return false;
                if (ins->type == nir_instr_type_tex) ++loadCnt;
                if (ins->type == nir_instr_type_intrinsic) {
                    const nir_intrinsic_op op = nir_instr_as_intrinsic(ins)->intrinsic;
                    if (op == nir_intrinsic_barrier ||
                        op == nir_intrinsic_demote || op == nir_intrinsic_demote_if ||
                        op == nir_intrinsic_terminate || op == nir_intrinsic_terminate_if ||
                        op == nir_intrinsic_ssbo_atomic || op == nir_intrinsic_ssbo_atomic_swap ||
                        op == nir_intrinsic_global_atomic || op == nir_intrinsic_global_atomic_swap ||
                        op == nir_intrinsic_shared_atomic || op == nir_intrinsic_shared_atomic_swap ||
                        op == nir_intrinsic_image_atomic || op == nir_intrinsic_image_atomic_swap ||
                        op == nir_intrinsic_bindless_image_atomic || op == nir_intrinsic_bindless_image_atomic_swap ||
                        op == nir_intrinsic_store_ssbo || op == nir_intrinsic_store_global ||
                        op == nir_intrinsic_store_global_offset || op == nir_intrinsic_store_shared ||
                        op == nir_intrinsic_image_store || op == nir_intrinsic_bindless_image_store ||
                        op == nir_intrinsic_store_output || op == nir_intrinsic_store_deref ||
                        op == nir_intrinsic_load_shared || op == nir_intrinsic_image_load ||
                        op == nir_intrinsic_bindless_image_load) {
                        return false;
                    }
                    if (op == nir_intrinsic_load_ssbo || isAnyGlobalLoad(op)) {
                        ++loadCnt;
                    }
                }
                if (ins->type != nir_instr_type_phi && ins->type != nir_instr_type_load_const &&
                    ins->type != nir_instr_type_undef) {
                    ++instrCnt;
                }
            }
        }
        return true;
    };

    if (!inspect(&loop->body, true)) return false;
    if (topExits.size() != 1 || loadCnt == 0u || loadCnt > 3u || instrCnt < 3u || instrCnt > 36u) return false;
    outExitIf = topExits[0];

    nir_cf_node *nextAfterIf = nir_cf_node_next(&outExitIf->cf_node);
    const bool emptyAfter = nextAfterIf && nextAfterIf->type == nir_cf_node_block &&
                            nir_cf_node_is_last(nextAfterIf) &&
                            exec_list_is_empty(&nir_cf_node_as_block(nextAfterIf)->instr_list);
    if (emptyAfter) {
        nir_cf_node *prevIf = nir_cf_node_prev(&outExitIf->cf_node);
        if (!prevIf || prevIf->type != nir_cf_node_block) return false;
        outBottomTested = true;
        return true;
    }

    nir_cf_node *prevIf = nir_cf_node_prev(&outExitIf->cf_node);
    if (!prevIf || prevIf != &nir_loop_first_block(loop)->cf_node) return false;
    if (!cfListHasOnlySimpleAluOrConst(nir_cf_node_as_block(prevIf))) return false;
    outBottomTested = false;
    return true;
}

// 5. 对只读、无内层分支的运行时循环做安全 2x/4x 局部展开
bool optPartialUnroll4x(nir_shader *nir, const shader::CompileKey &key) {
    if (optDisabled(key, shader::optDisableUnroll4, "TURNIP_DISABLE_UNROLL4")) return false;
    if (nir->info.stage != MESA_SHADER_COMPUTE) return false;

    auto loopEligible = [](nir_loop *loop, nir_phi_instr *ivPhi) -> bool {
        nir_block *headerBlk = nir_loop_first_block(loop);
        auto isHeaderPhi = [&](nir_def *d) -> bool {
            if (!d) return false;
            if (d == &ivPhi->def) return true;
            nir_instr *di = nir_def_instr(d);
            return di && di->type == nir_instr_type_phi && di->block == headerBlk;
        };
        auto isSmallConst = [](nir_def *d) -> bool {
            if (!d) return false;
            nir_instr *di = nir_def_instr(d);
            if (!di || di->type != nir_instr_type_load_const) return false;
            const auto *lc = nir_instr_as_load_const(di);
            return lc->def.bit_size <= 32u && lc->value[0].u64 <= 16ULL;
        };
        struct AddrCheck { bool usesIv, badMul; };
        std::unordered_map<nir_def *, AddrCheck> memo;
        std::function<AddrCheck(nir_def *, int)> checkAddr = [&](nir_def *d, int depth) -> AddrCheck {
            if (!d || depth > 24) return {false, false};
            if (isHeaderPhi(d)) return {true, false};
            if (auto it = memo.find(d); it != memo.end()) return it->second;
            memo[d] = {false, false};
            nir_instr *di = nir_def_instr(d);
            if (!di || !di->block || !isBlockInLoop(di->block, loop) || di->type != nir_instr_type_alu)
                return {false, false};
            const auto *alu = nir_instr_as_alu(di);
            bool anyIv = false, anyBad = false;
            if (alu->op == nir_op_imul || alu->op == nir_op_umul24 || alu->op == nir_op_imul24 ||
                alu->op == nir_op_imul_2x32_64 || alu->op == nir_op_umul_2x32_64) {
                AddrCheck c0 = checkAddr(alu->src[0].src.ssa, depth + 1);
                AddrCheck c1 = checkAddr(alu->src[1].src.ssa, depth + 1);
                anyIv = c0.usesIv || c1.usesIv;
                anyBad = c0.badMul || c1.badMul ||
                         (c0.usesIv && !isSmallConst(alu->src[1].src.ssa)) ||
                         (c1.usesIv && !isSmallConst(alu->src[0].src.ssa));
            } else {
                const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                for (unsigned i = 0; i < nsrc; ++i) {
                    AddrCheck ci = checkAddr(alu->src[i].src.ssa, depth + 1);
                    anyIv |= ci.usesIv;
                    anyBad |= ci.badMul;
                }
            }
            return memo[d] = {anyIv, anyBad};
        };

        bool hasLoad = false, bad = false;
        std::function<void(struct exec_list *)> scan = [&](struct exec_list *lst) {
            if (bad) return;
            foreach_list_typed(nir_cf_node, node, node, lst) {
                if (bad) return;
                if (node->type == nir_cf_node_if) {
                    nir_if *nif = nir_cf_node_as_if(node);
                    scan(&nif->then_list);
                    scan(&nif->else_list);
                    continue;
                }
                if (node->type != nir_cf_node_block) continue;
                nir_foreach_instr(ins, nir_cf_node_as_block(node)) {
                    if (ins->type == nir_instr_type_tex) {
                        const auto *tex = nir_instr_as_tex(ins);
                        if (tex->op != nir_texop_txf && tex->op != nir_texop_tex && tex->op != nir_texop_txl) {
                            bad = true;
                            return;
                        }
                        hasLoad = true;
                        for (unsigned si = 0; si < tex->num_srcs; ++si) {
                            if (checkAddr(tex->src[si].src.ssa, 0).badMul) { bad = true; return; }
                        }
                        continue;
                    }
                    if (ins->type != nir_instr_type_intrinsic) continue;
                    const auto *intr = nir_instr_as_intrinsic(ins);
                    if (intr->intrinsic == nir_intrinsic_load_ssbo) {
                        hasLoad = true;
                        if (checkAddr(intr->src[1].ssa, 0).badMul) { bad = true; return; }
                    } else if (isGlobalLoad(intr->intrinsic)) {
                        hasLoad = true;
                        if (checkAddr(intr->src[0].ssa, 0).badMul) { bad = true; return; }
                    } else if (isGlobalLoadOffset(intr->intrinsic)) {
                        hasLoad = true;
                        if (checkAddr(intr->src[0].ssa, 0).badMul || checkAddr(intr->src[1].ssa, 0).badMul) {
                            bad = true;
                            return;
                        }
                    }
                }
            }
        };
        scan(&loop->body);
        return !bad && hasLoad;
    };

    bool anyProgress = false;
    nir_foreach_function_impl(impl, nir) {
        nir_metadata_require(impl, nir_metadata_dominance_lca);
        std::vector<nir_loop *> loops;
        collectLoopsInCfList(&impl->body, loops, true);
        if (loops.empty()) continue;

        nir_builder b = nir_builder_create(impl);
        bool implChanged = false;

        for (nir_loop *loop : loops) {
            nir_cf_node *prevCf = nir_cf_node_prev(&loop->cf_node);
            nir_cf_node *nextCf = nir_cf_node_next(&loop->cf_node);
            if (!prevCf || prevCf->type != nir_cf_node_block || !nextCf || nextCf->type != nir_cf_node_block) continue;
            nir_block *preBlk = nir_cf_node_as_block(prevCf);
            nir_block *afterBlk = nir_cf_node_as_block(nextCf);
            nir_block *headerBlk = nir_loop_first_block(loop);

            nir_if *exitIf = nullptr;
            bool breakInThen = false, bottomTested = false;
            if (!checkUnrollLoopSafety(loop, exitIf, breakInThen, bottomTested)) continue;

            nir_def *condDef = exitIf->condition.ssa;
            bool hasInot = false;
            nir_instr *cins = nir_def_instr(condDef);
            if (cins && cins->type == nir_instr_type_alu &&
                nir_instr_as_alu(cins)->op == nir_op_inot &&
                nir_instr_as_alu(cins)->src[0].swizzle[0] == 0) {
                hasInot = true;
                condDef = nir_instr_as_alu(cins)->src[0].src.ssa;
                cins = nir_def_instr(condDef);
            }
            if (!cins || cins->type != nir_instr_type_alu) continue;
            const auto *cmpAlu = nir_instr_as_alu(cins);
            if (cmpAlu->src[0].swizzle[0] != 0 || cmpAlu->src[1].swizzle[0] != 0) continue;
            const nir_op cmpOp = cmpAlu->op;
            if (cmpOp != nir_op_ieq && cmpOp != nir_op_ine &&
                cmpOp != nir_op_ult && cmpOp != nir_op_uge &&
                cmpOp != nir_op_ilt && cmpOp != nir_op_ige) continue;
            if (cmpAlu->src[0].src.ssa->bit_size != 32 || cmpAlu->src[1].src.ssa->bit_size != 32) continue;

            const bool breakWhenTrue = (breakInThen != hasInot);
            nir_def *lhs = cmpAlu->src[0].src.ssa;
            nir_def *rhs = cmpAlu->src[1].src.ssa;
            if (!defStrictlyDominatesBlock(rhs, preBlk)) continue;

            nir_phi_instr *matchedPhi = nullptr;
            nir_def *initDef = nullptr;
            uint32_t stepVal = 0, stepShift = 0;
            bool cmpPreInc = false;
            nir_foreach_phi(phi, headerBlk) {
                if (phi->def.bit_size != 32 || phi->def.num_components != 1) continue;
                if (exec_list_length(&phi->srcs) != 2) continue;
                nir_phi_src *initSrc = nullptr, *backSrc = nullptr;
                nir_foreach_phi_src(ps, phi) {
                    if (ps->pred == preBlk) initSrc = ps;
                    else if (isBlockInLoop(ps->pred, loop)) backSrc = ps;
                }
                if (!initSrc || !backSrc || !initSrc->src.ssa || !backSrc->src.ssa) continue;
                if (!defStrictlyDominatesBlock(initSrc->src.ssa, preBlk)) continue;
                nir_instr *bins = nir_def_instr(backSrc->src.ssa);
                if (!bins || bins->type != nir_instr_type_alu) continue;
                const auto *balu = nir_instr_as_alu(bins);
                if (balu->op != nir_op_iadd || balu->src[0].swizzle[0] != 0 || balu->src[1].swizzle[0] != 0) continue;
                nir_def *sdef = balu->src[0].src.ssa == &phi->def ? balu->src[1].src.ssa :
                                (balu->src[1].src.ssa == &phi->def ? balu->src[0].src.ssa : nullptr);
                if (!sdef || nir_def_instr(sdef)->type != nir_instr_type_load_const) continue;
                const uint32_t sv = nir_instr_as_load_const(nir_def_instr(sdef))->value[0].u32;
                if (sv == 0 || sv > 1024 || (sv & (sv - 1u)) != 0u) continue;

                bool isPreInc = false;
                if (bottomTested) {
                    if (lhs == backSrc->src.ssa) isPreInc = false;
                    else if (lhs == &phi->def) isPreInc = true;
                    else continue;
                } else {
                    if (lhs != &phi->def) continue;
                }
                matchedPhi = phi;
                initDef = initSrc->src.ssa;
                stepVal = sv;
                stepShift = uint32_t(__builtin_ctz(sv));
                cmpPreInc = isPreInc;
                break;
            }
            if (!matchedPhi || !loopEligible(loop, matchedPhi)) continue;

            uint32_t unrollK = 4u;
            bool hasWideLoad = false;
            unsigned nonconstCnt = 0u;
            foreach_list_typed(nir_cf_node, node, node, &loop->body) {
                if (node->type != nir_cf_node_block) continue;
                nir_foreach_instr(ins, nir_cf_node_as_block(node)) {
                    if (ins->type != nir_instr_type_phi && ins->type != nir_instr_type_load_const &&
                        ins->type != nir_instr_type_undef) {
                        ++nonconstCnt;
                    }
                    if (ins->type == nir_instr_type_intrinsic) {
                        const auto *intr = nir_instr_as_intrinsic(ins);
                        if ((intr->intrinsic == nir_intrinsic_load_ssbo ||
                             isAnyGlobalLoad(intr->intrinsic)) &&
                            intr->def.num_components >= 2u) {
                            hasWideLoad = true;
                        }
                    }
                }
            }
            if (hasWideLoad && nonconstCnt >= 14u) unrollK = 2u;

            b.cursor = nir_after_block_before_jump(preBlk);
            nir_def *trips = nullptr;
            if (bottomTested && !cmpPreInc) {
                if ((cmpOp == nir_op_ieq && breakWhenTrue && stepVal == 1u) ||
                    (cmpOp == nir_op_ine && !breakWhenTrue && stepVal == 1u)) {
                    trips = nir_isub(&b, rhs, initDef);
                } else if ((cmpOp == nir_op_ult && !breakWhenTrue) || (cmpOp == nir_op_uge && breakWhenTrue)) {
                    nir_def *more = nir_ult(&b, initDef, rhs);
                    nir_def *diff = nir_iadd_imm(&b, nir_isub(&b, rhs, initDef), -1);
                    nir_def *extra = stepShift > 0 ? nir_ushr_imm(&b, diff, stepShift) : diff;
                    trips = nir_iadd_imm(&b, nir_bcsel(&b, more, extra, nir_imm_int(&b, 0)), 1);
                } else if ((cmpOp == nir_op_ilt && !breakWhenTrue) || (cmpOp == nir_op_ige && breakWhenTrue)) {
                    nir_def *more = nir_ilt(&b, initDef, rhs);
                    nir_def *diff = nir_iadd_imm(&b, nir_isub(&b, rhs, initDef), -1);
                    nir_def *extra = stepShift > 0 ? nir_ushr_imm(&b, diff, stepShift) : diff;
                    trips = nir_iadd_imm(&b, nir_bcsel(&b, more, extra, nir_imm_int(&b, 0)), 1);
                }
            } else if (bottomTested && cmpPreInc) {
                if ((cmpOp == nir_op_ieq && breakWhenTrue && stepVal == 1u) ||
                    (cmpOp == nir_op_ine && !breakWhenTrue && stepVal == 1u)) {
                    trips = nir_iadd_imm(&b, nir_isub(&b, rhs, initDef), 1);
                } else if ((cmpOp == nir_op_ult && !breakWhenTrue) || (cmpOp == nir_op_uge && breakWhenTrue)) {
                    nir_def *more = nir_ult(&b, initDef, rhs);
                    nir_def *num = nir_iadd_imm(&b, nir_isub(&b, rhs, initDef), int64_t(stepVal - 1u));
                    nir_def *extra = stepShift > 0 ? nir_ushr_imm(&b, num, stepShift) : num;
                    trips = nir_iadd_imm(&b, nir_bcsel(&b, more, extra, nir_imm_int(&b, 0)), 1);
                } else if ((cmpOp == nir_op_ilt && !breakWhenTrue) || (cmpOp == nir_op_ige && breakWhenTrue)) {
                    nir_def *more = nir_ilt(&b, initDef, rhs);
                    nir_def *num = nir_iadd_imm(&b, nir_isub(&b, rhs, initDef), int64_t(stepVal - 1u));
                    nir_def *extra = stepShift > 0 ? nir_ushr_imm(&b, num, stepShift) : num;
                    trips = nir_iadd_imm(&b, nir_bcsel(&b, more, extra, nir_imm_int(&b, 0)), 1);
                }
            } else {
                if ((cmpOp == nir_op_ult && !breakWhenTrue) || (cmpOp == nir_op_uge && breakWhenTrue)) {
                    nir_def *enter = nir_ult(&b, initDef, rhs);
                    nir_def *num = nir_iadd_imm(&b, nir_isub(&b, rhs, initDef), int64_t(stepVal - 1u));
                    nir_def *q = stepShift > 0 ? nir_ushr_imm(&b, num, stepShift) : num;
                    trips = nir_bcsel(&b, enter, q, nir_imm_int(&b, 0));
                } else if ((cmpOp == nir_op_ilt && !breakWhenTrue) || (cmpOp == nir_op_ige && breakWhenTrue)) {
                    nir_def *enter = nir_ilt(&b, initDef, rhs);
                    nir_def *num = nir_iadd_imm(&b, nir_isub(&b, rhs, initDef), int64_t(stepVal - 1u));
                    nir_def *q = stepShift > 0 ? nir_ushr_imm(&b, num, stepShift) : num;
                    trips = nir_bcsel(&b, enter, q, nir_imm_int(&b, 0));
                }
            }
            if (!trips) continue;

            const uint32_t unrollShift = unrollK == 2u ? 1u : 2u;
            nir_def *remQuads = nir_ushr_imm(&b, trips, unrollShift);
            nir_def *remTail = nir_iand_imm(&b, trips, unrollK - 1u);

            nir_convert_loop_to_lcssa(loop);
            nir_block *hdrLastBlk = nir_cf_node_as_block(nir_cf_node_prev(&exitIf->cf_node));
            nir_block *brkBlk = breakInThen ? nir_if_first_then_block(exitIf) : nir_if_first_else_block(exitIf);

            bool exitPhisOk = true;
            nir_foreach_phi(ephi, afterBlk) {
                if (exec_list_length(&ephi->srcs) != 1) { exitPhisOk = false; break; }
                nir_phi_src *es = exec_node_data(nir_phi_src, exec_list_get_head(&ephi->srcs), node);
                if (es->pred != brkBlk) { exitPhisOk = false; break; }
            }
            if (!exitPhisOk) continue;

            nir_foreach_phi_safe(ephi, afterBlk) {
                nir_phi_src *es = exec_node_data(nir_phi_src, exec_list_get_head(&ephi->srcs), node);
                nir_def *ereg = nir_decl_reg(&b, ephi->def.num_components, ephi->def.bit_size, 0);
                b.cursor = nir_after_block(hdrLastBlk);
                nir_store_reg(&b, es->src.ssa, ereg);
                b.cursor = nir_after_instr(&ephi->instr);
                nir_def_rewrite_uses(&ephi->def, nir_load_reg(&b, ereg));
                nir_instr_remove(&ephi->instr);
            }

            nir_lower_phis_to_regs_block(headerBlk, true);
            if (nir_instr *lastJ = nir_block_last_instr(nir_loop_last_block(loop));
                lastJ && lastJ->type == nir_instr_type_jump) {
                nir_instr_remove(lastJ);
            }

            nir_cf_list lpHeader, lpBody;
            nir_cf_extract(&lpHeader, nir_before_block(headerBlk), nir_before_cf_node(&exitIf->cf_node));
            nir_cf_extract(&lpBody, nir_after_cf_node(&exitIf->cf_node), nir_after_block(nir_loop_last_block(loop)));

            b.cursor = nir_before_cf_node(&loop->cf_node);
            nir_def *qReg = nir_decl_reg(&b, 1, 32, 0);
            nir_store_reg(&b, remQuads, qReg);
            nir_if *qguard = nir_push_if(&b, nir_ine_imm(&b, remQuads, 0));
            nir_loop *fastLoop = nir_push_loop(&b);
            for (uint32_t k = 0; k < unrollK; ++k) {
                struct hash_table *remap = _mesa_pointer_hash_table_create(nullptr);
                nir_cf_list_clone_and_reinsert(&lpHeader, &fastLoop->cf_node,
                                               nir_after_block(nir_loop_last_block(fastLoop)), remap);
                if (!bottomTested || !exec_list_is_empty(&lpBody.list)) {
                    nir_cf_list_clone_and_reinsert(&lpBody, &fastLoop->cf_node,
                                                   nir_after_block(nir_loop_last_block(fastLoop)), remap);
                }
                _mesa_hash_table_destroy(remap, nullptr);
            }
            b.cursor = nir_after_block(nir_loop_last_block(fastLoop));
            nir_def *qn = nir_iadd_imm(&b, nir_load_reg(&b, qReg), -1);
            nir_store_reg(&b, qn, qReg);
            nir_if *qexit = nir_push_if(&b, nir_ieq_imm(&b, qn, 0));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, qexit);
            nir_pop_loop(&b, fastLoop);
            nir_pop_if(&b, qguard);

            nir_cf_reinsert(&lpHeader, nir_before_cf_node(&exitIf->cf_node));
            nir_cf_reinsert(&lpBody, nir_after_cf_node(&exitIf->cf_node));

            if (bottomTested) {
                nir_cf_list tailWrap;
                nir_cf_extract(&tailWrap, nir_before_cf_node(&loop->cf_node), nir_after_cf_node(&loop->cf_node));
                b.cursor = nir_after_cf_node(&qguard->cf_node);
                nir_if *tguard = nir_push_if(&b, nir_ine_imm(&b, remTail, 0));
                nir_cf_reinsert(&tailWrap, nir_before_block(nir_if_first_then_block(tguard)));
                nir_pop_if(&b, tguard);
            }

            implChanged = true;
            anyProgress = true;
        }
        if (implChanged) {
            nir_lower_reg_intrinsics_to_ssa_impl(impl);
            (void)nir_progress(true, impl, nir_metadata_none);
        }
    }
    if (anyProgress) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_dce(nir);
        nir_opt_cse(nir);
        nir_opt_dead_cf(nir);
        nir_opt_if(nir, nir_opt_if_optimize_phi_true_false);
        nir_opt_remove_phis(nir);
    }
    return anyProgress;
}

uint32_t knownZeroBits32(nir_def *d, int depth = 0) {
    if (!d || d->bit_size != 32u || d->num_components != 1u || depth > 8) return 0u;
    const nir_instr *ins = nir_def_instr(d);
    if (!ins) return 0u;
    if (ins->type == nir_instr_type_load_const) return ~nir_instr_as_load_const(ins)->value[0].u32;
    if (ins->type != nir_instr_type_alu) return 0u;
    const auto *alu = nir_instr_as_alu(ins);
    switch (alu->op) {
    case nir_op_mov:
        return knownZeroBits32(alu->src[0].src.ssa, depth + 1);
    case nir_op_ishl: {
        if (!nir_src_is_const(alu->src[1].src)) return 0u;
        const uint32_t sh = nir_src_as_uint(alu->src[1].src) & 31u;
        if (sh == 0u) return knownZeroBits32(alu->src[0].src.ssa, depth + 1);
        return ((1u << sh) - 1u) | (knownZeroBits32(alu->src[0].src.ssa, depth + 1) << sh);
    }
    case nir_op_ushr: {
        if (!nir_src_is_const(alu->src[1].src)) return 0u;
        const uint32_t sh = nir_src_as_uint(alu->src[1].src) & 31u;
        const uint32_t high = sh == 0u ? 0u : (~0u << (32u - sh));
        return high | (knownZeroBits32(alu->src[0].src.ssa, depth + 1) >> sh);
    }
    case nir_op_iand:
        return knownZeroBits32(alu->src[0].src.ssa, depth + 1) | knownZeroBits32(alu->src[1].src.ssa, depth + 1);
    case nir_op_ior:
        return knownZeroBits32(alu->src[0].src.ssa, depth + 1) & knownZeroBits32(alu->src[1].src.ssa, depth + 1);
    case nir_op_imul: {
        uint32_t zc = 0u, otherZ = 0u;
        for (int s = 0; s < 2; ++s) {
            if (nir_src_is_const(alu->src[s].src)) {
                const uint32_t c = nir_src_as_uint(alu->src[s].src);
                if (c == 0u) return 0xFFFFFFFFu;
                zc = uint32_t(__builtin_ctz(c));
                otherZ = knownZeroBits32(alu->src[1 - s].src.ssa, depth + 1);
                break;
            }
        }
        const uint32_t z0 = knownZeroBits32(alu->src[0].src.ssa, depth + 1);
        const uint32_t z1 = knownZeroBits32(alu->src[1].src.ssa, depth + 1);
        const uint32_t tz0 = ~z0 == 0u ? 32u : uint32_t(__builtin_ctz(~z0));
        const uint32_t tz1 = ~z1 == 0u ? 32u : uint32_t(__builtin_ctz(~z1));
        const uint32_t to = ~otherZ == 0u ? 32u : uint32_t(__builtin_ctz(~otherZ));
        const uint32_t tot = std::min(32u, std::max(zc + to, tz0 + tz1));
        return tot >= 32u ? 0xFFFFFFFFu : (tot > 0u ? ((1u << tot) - 1u) : 0u);
    }
    case nir_op_iadd: {
        const uint32_t z0 = knownZeroBits32(alu->src[0].src.ssa, depth + 1);
        const uint32_t z1 = knownZeroBits32(alu->src[1].src.ssa, depth + 1);
        const uint32_t tz0 = ~z0 == 0u ? 32u : uint32_t(__builtin_ctz(~z0));
        const uint32_t tz1 = ~z1 == 0u ? 32u : uint32_t(__builtin_ctz(~z1));
        const uint32_t tot = std::min(tz0, tz1);
        return tot >= 32u ? 0xFFFFFFFFu : (tot > 0u ? ((1u << tot) - 1u) : 0u);
    }
    default:
        return 0u;
    }
}

// 6. 将确定位不相交的 `ior(x, const k)` 改写为 `iadd_imm(x, k)`，便于后续向量化与偏移折叠
void rewriteDisjointIorToIadd(nir_shader *nir, const shader::CompileKey &key) {
    if (optDisabled(key, shader::optDisableIorToIadd, "TURNIP_DISABLE_IOR_TO_IADD")) return;

    bool progress = false;
    nir_foreach_function_impl(impl, nir) {
        bool implProg = false;
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                auto *alu = nir_instr_as_alu(instr);
                if (alu->op != nir_op_ior || alu->def.bit_size != 32u || alu->def.num_components != 1u) continue;
                int cIdx = -1;
                uint32_t k = 0u;
                for (int s = 0; s < 2; ++s) {
                    if (nir_src_is_const(alu->src[s].src)) {
                        const uint32_t v = nir_src_as_uint(alu->src[s].src);
                        if (v != 0u) { cIdx = s; k = v; break; }
                    }
                }
                if (cIdx < 0) continue;
                nir_def *dyn = alu->src[1 - cIdx].src.ssa;
                if ((knownZeroBits32(dyn) & k) != k) continue;
                nir_builder b = nir_builder_at(nir_before_instr(instr));
                nir_def_rewrite_uses(&alu->def, nir_iadd_imm(&b, dyn, int64_t(int32_t(k))));
                nir_instr_remove(instr);
                implProg = true;
            }
        }
        if (implProg) {
            (void)nir_progress(true, impl, nir_metadata_control_flow);
            progress = true;
        }
    }
    if (progress) {
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_algebraic(nir);
        nir_opt_cse(nir);
        nir_opt_dce(nir);
    }
}

// 7. 将安全流向内存地址/纹理坐标的 32-bit 索引乘法降级为 umul24 / imul24
bool optLowerAddrImulTo24bit(nir_shader *nir, const shader::CompileKey &key) {
    if (optDisabled(key, shader::optDisableAddrImul24, "TURNIP_DISABLE_ADDR_IMUL24")) return false;
    if (nir->info.stage != MESA_SHADER_COMPUTE) return false;

    std::function<bool(nir_def *, int)> isKnownNonneg24 = [&](nir_def *d, int depth) -> bool {
        if (!d || depth > 8) return false;
        const nir_instr *ins = nir_def_instr(d);
        if (!ins) return false;
        if (ins->type == nir_instr_type_load_const) {
            const auto *lc = nir_instr_as_load_const(ins);
            return lc->def.bit_size <= 32u && lc->value[0].u32 <= 0x00FFFFFFu;
        }
        if (ins->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(ins)->intrinsic) {
            case nir_intrinsic_load_workgroup_id:
            case nir_intrinsic_load_local_invocation_id:
            case nir_intrinsic_load_local_invocation_index:
            case nir_intrinsic_load_workgroup_size:
            case nir_intrinsic_load_num_workgroups:
            case nir_intrinsic_load_global_invocation_id:
            case nir_intrinsic_load_subgroup_invocation:
                return true;
            default:
                return false;
            }
        }
        if (ins->type == nir_instr_type_alu) {
            const auto *alu = nir_instr_as_alu(ins);
            switch (alu->op) {
            case nir_op_ushr:
                return nir_src_is_const(alu->src[1].src) && (nir_src_as_uint(alu->src[1].src) & 31u) >= 8u;
            case nir_op_iand:
                return (nir_src_is_const(alu->src[0].src) && nir_src_as_uint(alu->src[0].src) <= 0x00FFFFFFu) ||
                       (nir_src_is_const(alu->src[1].src) && nir_src_as_uint(alu->src[1].src) <= 0x00FFFFFFu);
            case nir_op_umax:
            case nir_op_umin:
                return isKnownNonneg24(alu->src[0].src.ssa, depth + 1) && isKnownNonneg24(alu->src[1].src.ssa, depth + 1);
            case nir_op_imax:
                return (nir_src_is_const(alu->src[0].src) && int32_t(nir_src_as_uint(alu->src[0].src)) >= 0) ||
                       (nir_src_is_const(alu->src[1].src) && int32_t(nir_src_as_uint(alu->src[1].src)) >= 0);
            case nir_op_u2u32:
                return alu->src[0].src.ssa && alu->src[0].src.ssa->bit_size <= 16u;
            default:
                return false;
            }
        }
        return false;
    };

    auto isSafeAddrAlu = [](nir_op op) -> bool {
        switch (op) {
        case nir_op_iadd: case nir_op_isub: case nir_op_imul: case nir_op_imul24: case nir_op_umul24:
        case nir_op_imad24_ir3: case nir_op_umul_high: case nir_op_imul_high:
        case nir_op_ishl: case nir_op_ishr: case nir_op_ushr:
        case nir_op_iand: case nir_op_ior:
        case nir_op_imax: case nir_op_imin: case nir_op_umax: case nir_op_umin:
        case nir_op_ineg: case nir_op_iabs: case nir_op_bcsel: case nir_op_mov:
        case nir_op_vec2: case nir_op_vec3: case nir_op_vec4:
        case nir_op_u2u64: case nir_op_i2i64: case nir_op_u2u32: case nir_op_i2i32:
        case nir_op_u2u16: case nir_op_i2i16:
        case nir_op_pack_64_2x32: case nir_op_pack_64_2x32_split:
        case nir_op_unpack_64_2x32_split_x: case nir_op_unpack_64_2x32_split_y:
        case nir_op_extract_u16: case nir_op_extract_i16:
        case nir_op_ilt: case nir_op_ige: case nir_op_ult: case nir_op_uge:
        case nir_op_ieq: case nir_op_ine: case nir_op_inot:
            return true;
        default:
            return false;
        }
    };

    auto flowsSafelyToAddr = [&](nir_def *root) -> bool {
        std::unordered_set<nir_def *> vis;
        std::queue<nir_def *> q;
        vis.insert(root);
        q.push(root);
        bool reachedAddr = false;

        while (!q.empty()) {
            nir_def *cur = q.front();
            q.pop();
            nir_foreach_use_including_if(u, cur) {
                if (nir_src_is_if(u)) continue;
                nir_instr *ins = nir_src_use_instr(u);
                if (!ins) return false;
                if (ins->type == nir_instr_type_intrinsic) {
                    const auto *intr = nir_instr_as_intrinsic(ins);
                    switch (intr->intrinsic) {
                    case nir_intrinsic_load_ssbo:
                        if (u == &intr->src[1]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_store_ssbo:
                        if (u == &intr->src[2]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_load_global:
                        if (u == &intr->src[0]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_load_global_offset:
                case nir_intrinsic_load_global_constant_offset:
                        if (u == &intr->src[0] || u == &intr->src[1]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_store_global:
                        if (u == &intr->src[1]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_store_global_offset:
                        if (u == &intr->src[1] || u == &intr->src[2]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_load_shared:
                        if (u == &intr->src[0]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_store_shared:
                        if (u == &intr->src[1]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_load_ubo:
                        if (u == &intr->src[1]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_ssbo_atomic:
                    case nir_intrinsic_ssbo_atomic_swap:
                        if (u == &intr->src[1]) reachedAddr = true; else return false;
                        break;
                    case nir_intrinsic_image_load:
                    case nir_intrinsic_bindless_image_load:
                    case nir_intrinsic_image_store:
                    case nir_intrinsic_bindless_image_store:
                        if (u == &intr->src[1]) reachedAddr = true; else return false;
                        break;
                    default:
                        return false;
                    }
                } else if (ins->type == nir_instr_type_tex) {
                    const auto *tex = nir_instr_as_tex(ins);
                    bool coordOnly = false;
                    for (unsigned i = 0; i < tex->num_srcs; ++i) {
                        if (u == &tex->src[i].src && tex->src[i].src_type == nir_tex_src_coord) coordOnly = true;
                    }
                    if (!coordOnly) return false;
                    reachedAddr = true;
                } else if (ins->type == nir_instr_type_phi) {
                    nir_def *pd = &nir_instr_as_phi(ins)->def;
                    if (vis.insert(pd).second) {
                        if (vis.size() > 160u) return false;
                        q.push(pd);
                    }
                } else if (ins->type == nir_instr_type_alu) {
                    auto *ualu = nir_instr_as_alu(ins);
                    if (!isSafeAddrAlu(ualu->op)) return false;
                    if (vis.insert(&ualu->def).second) {
                        if (vis.size() > 160u) return false;
                        q.push(&ualu->def);
                    }
                } else {
                    return false;
                }
            }
        }
        return reachedAddr;
    };

    std::function<unsigned(nir_def *, int)> nonThreadRisk = [&](nir_def *d, int depth) -> unsigned {
        if (!d || depth > 8) return 0u;
        const nir_instr *ins = nir_def_instr(d);
        if (!ins) return 0u;
        if (ins->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(ins)->intrinsic) {
            case nir_intrinsic_image_load:
            case nir_intrinsic_bindless_image_load:
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
            case nir_intrinsic_shared_atomic:
            case nir_intrinsic_shared_atomic_swap:
                return 2u;
            default:
                return 0u;
            }
        }
        if (ins->type == nir_instr_type_tex) return 2u;
        if (ins->type == nir_instr_type_alu) {
            const auto *alu = nir_instr_as_alu(ins);
            switch (alu->op) {
            case nir_op_imul: case nir_op_imul24: case nir_op_umul24:
            case nir_op_imad24_ir3: case nir_op_imul_high: case nir_op_umul_high:
                return std::min(4u, 1u + std::max(nonThreadRisk(alu->src[0].src.ssa, depth + 1),
                                                  nonThreadRisk(alu->src[1].src.ssa, depth + 1)));
            case nir_op_bcsel:
                return std::max(nonThreadRisk(alu->src[1].src.ssa, depth + 1),
                                nonThreadRisk(alu->src[2].src.ssa, depth + 1));
            case nir_op_iadd: case nir_op_isub: case nir_op_ishl: case nir_op_ior:
            case nir_op_mov: case nir_op_u2u32: case nir_op_i2i32: case nir_op_ineg: case nir_op_iabs: {
                unsigned m = 0u;
                const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                for (unsigned i = 0; i < nsrc; ++i) m = std::max(m, nonThreadRisk(alu->src[i].src.ssa, depth + 1));
                return m;
            }
            default:
                return 0u;
            }
        }
        return 0u;
    };

    auto isGridOrLocal = [](nir_def *d, bool &isWgid, bool &isWgs, bool &isLid) {
        isWgid = isWgs = isLid = false;
        if (!d) return;
        const nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_intrinsic) return;
        const auto op = nir_instr_as_intrinsic(ins)->intrinsic;
        if (op == nir_intrinsic_load_workgroup_id) isWgid = true;
        else if (op == nir_intrinsic_load_workgroup_size) isWgs = true;
        else if (op == nir_intrinsic_load_local_invocation_id) isLid = true;
    };

    auto constOk = [](nir_def *d, bool &isPow2) -> bool {
        isPow2 = false;
        if (!d) return true;
        const nir_instr *ins = nir_def_instr(d);
        if (!ins || ins->type != nir_instr_type_load_const) return true;
        const auto *lc = nir_instr_as_load_const(ins);
        if (lc->def.bit_size > 32u) return false;
        const uint32_t uv = lc->value[0].u32;
        if ((uv != 0u && (uv & (uv - 1u)) == 0u) || (uv != 0u && (uv & 3u) == 0u && uv <= 64u))
            isPow2 = true;
        const int32_t sv = int32_t(uv);
        return sv >= -8388608 && sv <= 8388607;
    };

    bool anyProgress = false;
    nir_foreach_function_impl(impl, nir) {
        std::vector<nir_loop *> allLoops;
        collectLoopsInCfList(&impl->body, allLoops, false);
        std::unordered_set<nir_block *> loopHeaders;
        for (nir_loop *lp : allLoops) loopHeaders.insert(nir_loop_first_block(lp));

        auto dependsOnThreadOrIv = [&](nir_def *root) -> bool {
            if (!root) return false;
            std::unordered_set<nir_def *> vis;
            std::queue<nir_def *> q;
            vis.insert(root);
            q.push(root);
            while (!q.empty()) {
                nir_def *cur = q.front();
                q.pop();
                const nir_instr *ins = nir_def_instr(cur);
                if (!ins) continue;
                if (ins->type == nir_instr_type_intrinsic) {
                    switch (nir_instr_as_intrinsic(ins)->intrinsic) {
                    case nir_intrinsic_load_workgroup_id:
                    case nir_intrinsic_load_local_invocation_id:
                    case nir_intrinsic_load_local_invocation_index:
                    case nir_intrinsic_load_global_invocation_id:
                    case nir_intrinsic_load_subgroup_invocation:
                        return true;
                    default:
                        break;
                    }
                } else if (ins->type == nir_instr_type_phi) {
                    const auto *phi = nir_instr_as_phi(ins);
                    if (loopHeaders.count(phi->instr.block)) return true;
                    nir_foreach_phi_src(ps, phi) {
                        if (ps->src.ssa && vis.insert(ps->src.ssa).second && vis.size() <= 64u) q.push(ps->src.ssa);
                    }
                } else if (ins->type == nir_instr_type_alu) {
                    const auto *alu = nir_instr_as_alu(ins);
                    const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                    for (unsigned i = 0; i < nsrc; ++i) {
                        nir_def *sd = alu->src[i].src.ssa;
                        if (sd && vis.insert(sd).second && vis.size() <= 64u) q.push(sd);
                    }
                }
            }
            return false;
        };

        bool implChanged = false;
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_alu) continue;
                auto *alu = nir_instr_as_alu(instr);
                if (alu->op != nir_op_imul || alu->def.bit_size != 32u || alu->def.num_components != 1u) continue;
                nir_def *s0 = alu->src[0].src.ssa, *s1 = alu->src[1].src.ssa;
                if (!s0 || !s1) continue;
                bool pow20 = false, pow21 = false;
                if (!constOk(s0, pow20) || !constOk(s1, pow21) || pow20 || pow21) continue;

                // 严格要求数据流向地址/坐标，防止纯数值计算在大网格下溢出截断
                if (!flowsSafelyToAddr(&alu->def)) continue;

                bool wgid0 = false, wgs0 = false, lid0 = false, wgid1 = false, wgs1 = false, lid1 = false;
                isGridOrLocal(s0, wgid0, wgs0, lid0);
                isGridOrLocal(s1, wgid1, wgs1, lid1);
                if ((wgid0 && wgs1) || (wgid1 && wgs0) || lid0 || lid1) {
                    alu->op = nir_op_umul24;
                    implChanged = anyProgress = true;
                    continue;
                }
                const bool dep0 = dependsOnThreadOrIv(s0), dep1 = dependsOnThreadOrIv(s1);
                if (!dep0 && !dep1) continue;
                if ((!dep0 && nonThreadRisk(s0, 0) >= 2u) || (!dep1 && nonThreadRisk(s1, 0) >= 2u)) continue;

                alu->op = (isKnownNonneg24(s0, 0) && isKnownNonneg24(s1, 0)) ? nir_op_umul24 : nir_op_imul24;
                implChanged = anyProgress = true;
            }
        }
        if (implChanged) (void)nir_progress(true, impl, nir_metadata_control_flow);
    }
    return anyProgress;
}

// 8. 将循环内仅流向单一条件 bcsel 的昂贵 SFU 下沉至对应分支
void optSinkLoopSfuIntoIf(nir_shader *nir, const shader::CompileKey &key) {
    if (optDisabled(key, shader::optDisableSinkLoopSfu, "TURNIP_DISABLE_SINK_LOOP_SFU")) return;
    if (nir->info.stage != MESA_SHADER_COMPUTE) return;

    nir_foreach_function_impl(impl, nir) {
        for (int iter = 0; iter < 16; ++iter) {
            bool iterChanged = false;
            nir_foreach_block(blk, impl) {
                if (!blockIsInsideAnyLoop(blk)) continue;

                std::vector<nir_instr *> blkInstrs;
                std::unordered_map<nir_instr *, size_t> orderOf;
                nir_foreach_instr(ins, blk) {
                    orderOf[ins] = blkInstrs.size();
                    blkInstrs.push_back(ins);
                }

                for (size_t i = 0; i < blkInstrs.size(); ++i) {
                    nir_instr *ins = blkInstrs[i];
                    if (ins->type != nir_instr_type_alu) continue;
                    auto *sfu = nir_instr_as_alu(ins);
                    if (sfu->op != nir_op_frsq && sfu->op != nir_op_frcp && sfu->op != nir_op_fsqrt) continue;
                    if (sfu->def.num_components != 1u) continue;

                    std::unordered_set<nir_instr *> coneSet, bcselSet;
                    std::vector<nir_alu_instr *> bcsels;
                    std::queue<nir_alu_instr *> q;
                    coneSet.insert(&sfu->instr);
                    q.push(sfu);

                    nir_def *condSsa = nullptr;
                    uint8_t condSwiz = 0u;
                    bool inTrueArm = true, ok = true;

                    while (!q.empty() && ok) {
                        nir_alu_instr *cur = q.front();
                        q.pop();
                        nir_foreach_use_including_if(u, &cur->def) {
                            if (nir_src_is_if(u)) { ok = false; break; }
                            nir_instr *uins = nir_src_use_instr(u);
                            if (!uins || uins->block != blk || uins->type != nir_instr_type_alu) { ok = false; break; }
                            auto *ualu = nir_instr_as_alu(uins);
                            if (ualu->op == nir_op_bcsel) {
                                if (u == &ualu->src[0].src) { ok = false; break; }
                                const bool armTrue = (u == &ualu->src[1].src);
                                if (!armTrue && u != &ualu->src[2].src) { ok = false; break; }
                                nir_def *c = ualu->src[0].src.ssa;
                                const uint8_t csw = ualu->src[0].swizzle[0];
                                if (!c || c->bit_size != 1u) { ok = false; break; }
                                if (bcsels.empty()) {
                                    condSsa = c; condSwiz = csw; inTrueArm = armTrue;
                                } else if (c != condSsa || csw != condSwiz || armTrue != inTrueArm) {
                                    ok = false; break;
                                }
                                if (bcselSet.insert(&ualu->instr).second) {
                                    if (bcsels.size() >= 8u) { ok = false; break; }
                                    bcsels.push_back(ualu);
                                }
                            } else if (coneSet.insert(&ualu->instr).second) {
                                if (coneSet.size() > 24u) { ok = false; break; }
                                q.push(ualu);
                            }
                        }
                    }
                    if (!ok || bcsels.empty() || !condSsa) continue;
                    nir_instr *condIns = nir_def_instr(condSsa);
                    if (!condIns || coneSet.count(condIns) || bcselSet.count(condIns)) continue;

                    size_t firstIdx = blkInstrs.size(), lastIdx = 0u;
                    for (nir_alu_instr *bcs : bcsels) {
                        const size_t bi = orderOf[&bcs->instr];
                        firstIdx = std::min(firstIdx, bi);
                        lastIdx = std::max(lastIdx, bi);
                    }
                    auto *firstBcsel = nir_instr_as_alu(blkInstrs[firstIdx]);
                    if (condIns->block == blk && orderOf[condIns] >= firstIdx) continue;

                    std::vector<nir_instr *> hoistList;
                    std::unordered_set<nir_instr *> hoistSet;
                    bool validDeps = true;
                    for (size_t k = firstIdx + 1u; k < lastIdx && validDeps; ++k) {
                        nir_instr *mid = blkInstrs[k];
                        if (coneSet.count(mid) || bcselSet.count(mid)) continue;
                        if (mid->type == nir_instr_type_load_const) {
                            hoistList.push_back(mid); hoistSet.insert(mid); continue;
                        }
                        if (mid->type != nir_instr_type_alu) { validDeps = false; break; }
                        const auto *malu = nir_instr_as_alu(mid);
                        for (unsigned si = 0; si < nir_op_infos[malu->op].num_inputs; ++si) {
                            nir_instr *sins = nir_def_instr(malu->src[si].src.ssa);
                            if (!sins || coneSet.count(sins) || bcselSet.count(sins) ||
                                (sins->block == blk && orderOf[sins] >= firstIdx && !hoistSet.count(sins))) {
                                validDeps = false; break;
                            }
                        }
                        if (validDeps) { hoistList.push_back(mid); hoistSet.insert(mid); }
                    }
                    if (!validDeps) continue;

                    for (nir_instr *cins : coneSet) {
                        const auto *calu = nir_instr_as_alu(cins);
                        for (unsigned si = 0; si < nir_op_infos[calu->op].num_inputs; ++si) {
                            nir_instr *sins = nir_def_instr(calu->src[si].src.ssa);
                            if (!sins) { validDeps = false; break; }
                            if (coneSet.count(sins)) continue;
                            if (bcselSet.count(sins) ||
                                (sins->block == blk && orderOf[sins] >= firstIdx && !hoistSet.count(sins))) {
                                validDeps = false; break;
                            }
                        }
                        if (!validDeps) break;
                    }
                    if (!validDeps) continue;

                    for (nir_alu_instr *bcs : bcsels) {
                        const nir_alu_src &skipSrc = inTrueArm ? bcs->src[2] : bcs->src[1];
                        const nir_alu_src &takenSrc = inTrueArm ? bcs->src[1] : bcs->src[2];
                        nir_instr *skipIns = nir_def_instr(skipSrc.src.ssa);
                        nir_instr *takenIns = nir_def_instr(takenSrc.src.ssa);
                        if (!skipIns || coneSet.count(skipIns) || bcselSet.count(skipIns) ||
                            !takenIns || !coneSet.count(takenIns) ||
                            (skipIns->block == blk && orderOf[skipIns] >= firstIdx && !hoistSet.count(skipIns))) {
                            validDeps = false; break;
                        }
                    }
                    if (!validDeps) continue;

                    std::vector<nir_instr *> orderedCone;
                    orderedCone.reserve(coneSet.size());
                    for (nir_instr *bi : blkInstrs) {
                        if (coneSet.count(bi)) orderedCone.push_back(bi);
                    }
                    for (nir_instr *hi : hoistList) nir_instr_move(nir_before_instr(&firstBcsel->instr), hi);

                    nir_builder b = nir_builder_at(nir_before_instr(&firstBcsel->instr));
                    nir_def *condVal = (condSsa->num_components == 1u && condSwiz == 0u)
                                           ? condSsa : nir_channel(&b, condSsa, condSwiz);
                    if (!inTrueArm) condVal = nir_inot(&b, condVal);
                    nir_if *nif = nir_push_if(&b, condVal);
                    nir_block *thenBlk = nir_if_first_then_block(nif);
                    nir_block *elseBlk = nir_if_first_else_block(nif);
                    for (nir_instr *ci : orderedCone) nir_instr_move(nir_after_block(thenBlk), ci);
                    nir_pop_if(&b, nif);

                    nir_block *afterBlk = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
                    auto matSrc = [&](nir_block *target, const nir_alu_src &asrc, unsigned nc) -> nir_def * {
                        bool identity = asrc.src.ssa->num_components == nc;
                        for (unsigned c = 0; identity && c < nc; ++c) identity = asrc.swizzle[c] == c;
                        if (identity) return asrc.src.ssa;
                        b.cursor = nir_after_block(target);
                        unsigned swiz[16]{};
                        for (unsigned c = 0; c < nc; ++c) swiz[c] = asrc.swizzle[c];
                        return nir_swizzle(&b, asrc.src.ssa, swiz, nc);
                    };

                    for (nir_alu_instr *bcs : bcsels) {
                        const unsigned nc = bcs->def.num_components, bs = bcs->def.bit_size;
                        nir_def *vTaken = matSrc(thenBlk, inTrueArm ? bcs->src[1] : bcs->src[2], nc);
                        nir_def *vSkip = matSrc(elseBlk, inTrueArm ? bcs->src[2] : bcs->src[1], nc);
                        nir_phi_instr *phi = nir_phi_instr_create(nir);
                        nir_def_init(&phi->instr, &phi->def, nc, bs);
                        nir_phi_instr_add_src(phi, thenBlk, vTaken);
                        nir_phi_instr_add_src(phi, elseBlk, vSkip);
                        b.cursor = nir_before_block(afterBlk);
                        nir_builder_instr_insert(&b, &phi->instr);
                        nir_def_rewrite_uses(&bcs->def, &phi->def);
                        nir_instr_remove(&bcs->instr);
                    }

                    iterChanged = true;
                    (void)nir_progress(true, impl, nir_metadata_none);
                    break;
                }
                if (iterChanged) break;
            }
            if (!iterChanged) break;
        }
    }
}

void runCleanups(nir_shader *nir, int maxIters, bool withPeephole) {
    nir_opt_peephole_select_options peepholeOpts{};
    peepholeOpts.limit = 16;
    peepholeOpts.indirect_load_ok = true;
    peepholeOpts.expensive_alu_ok = true;
    for (int iter = 0; iter < maxIters; ++iter) {
        bool p = false;
        p |= nir_opt_copy_prop(nir);
        p |= nir_opt_constant_folding(nir);
        p |= nir_opt_algebraic(nir);
        if (withPeephole) p |= nir_opt_peephole_select(nir, &peepholeOpts);
        p |= nir_opt_dce(nir);
        p |= nir_opt_cse(nir);
        p |= nir_opt_dead_cf(nir);
        p |= nir_opt_remove_phis(nir);
        if (!p) break;
    }
}

}  // namespace

void optimizeComputeNir(nir_shader *nir, const shader::CompileKey &key, shader::CompiledStage &stage) {
    if (!nir || nir->info.stage != MESA_SHADER_COMPUTE) return;
    if (optDisabled(key, shader::optDisableComputeOpt, "TURNIP_DISABLE_COMPUTE_OPT")) return;
    runCleanups(nir, 2, false);
    applyAndReflectDivSpecs(nir, key, stage);
    promoteReadOnlyBuffersToIsam(nir, key, stage);
    promoteReadOnlyGlobalLoads(nir, key, stage);
    if (optLoopStrengthReduction(nir, key)) runCleanups(nir, 2, false);
    if (optFlattenRoIneGuardInLoops(nir, key, stage)) runCleanups(nir, 2, false);
    if (optPartialUnroll4x(nir, key)) {
        optLoopStrengthReduction(nir, key);
        runCleanups(nir, 3, true);
    }
    promoteReadOnlyGlobalLoads(nir, key, stage);
    rewriteDisjointIorToIadd(nir, key);
    if (optLowerAddrImulTo24bit(nir, key)) {
        nir_opt_algebraic(nir);
        nir_opt_cse(nir);
        nir_opt_copy_prop(nir);
        nir_opt_dce(nir);
    }
    optSinkLoopSfuIntoIf(nir, key);
}

}  // namespace compiler
