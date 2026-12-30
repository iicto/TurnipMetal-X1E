// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "machine_code.h"
#include "compute_opt.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "tu_descriptor_set.h"
#include "tu_lrz.h"
#include "tu_shader.h"
#include "util/blob.h"
#include "vk_alloc.h"

namespace compiler {

struct CodeGenerator::State {
    struct fd_dev_id id{};
    struct fd_dev_info info{};
    tu_compiler compiler{};
};

CodeGenerator::CodeGenerator() : state(std::make_unique<State>()) {
    state->id.chip_id = shader::chipID;
    state->info = fd_dev_info(&state->id);
    tu_compiler_options options{};
    options.no_multi_pos = true;                       // or the most views allowed would be what every draw has
    if (tu_compiler_init(&state->compiler, &state->id, &state->info, &options, state->info.props.max_sets - 1, state->info.props.supports_double_threadsize, shader::ucheTrapBase,
                         vk_default_allocator()) != VK_SUCCESS)
        throw Refusal("The GPU's compiler does not start");
    // Turnip's is Vulkan's limit, and numbers known to be that small are multiplied as 16 bits. Metal and the GPU go on beyond it.
    std::ranges::fill(state->compiler.ir3->nir_options.max_workgroup_count, 0);
}

CodeGenerator::~CodeGenerator() { tu_compiler_finish(&state->compiler); }

const nir_shader_compiler_options *CodeGenerator::options() const { return ir3_get_compiler_options(state->compiler.ir3); }

namespace {

// Slots of the argument record lead to descriptors that exist whether or not the code that uses them runs.
bool fromRecord(nir_def *slot) {
    auto scalar = nir_scalar_resolved(slot, 0);
    while (nir_scalar_is_alu(scalar) && (nir_scalar_alu_op(scalar) == nir_op_u2u32 || nir_scalar_alu_op(scalar) == nir_op_u2u64 || nir_scalar_alu_op(scalar) == nir_op_iadd))
        scalar = nir_scalar_chase_alu_src(scalar, 0);
    return nir_scalar_is_intrinsic(scalar) && nir_scalar_intrinsic_op(scalar) == nir_intrinsic_load_deref &&
           (nir_intrinsic_access(nir_instr_as_intrinsic(nir_def_instr(scalar.def))) & ACCESS_CAN_SPECULATE);
}

// Conservative uniformity check for descriptor heap slots so Turnip/ir3 can drop redundant non_uniform flags (getone/waterfall).
bool isUniformSlot(nir_def *def, std::unordered_map<nir_def *, bool> &memo) {
    if (auto it = memo.find(def); it != memo.end()) return it->second;
    memo.emplace(def, false);
    if (!def->divergent) {
        memo[def] = true;
        return true;
    }
    bool uniform = false;
    auto *instr = nir_def_instr(def);
    switch (instr->type) {
    case nir_instr_type_load_const:
        uniform = true;
        break;
    case nir_instr_type_deref: {
        auto *d = nir_instr_as_deref(instr);
        if (d->deref_type == nir_deref_type_var)
            uniform = !nir_deref_mode_is_one_of(d, nir_var_function_temp | nir_var_shader_temp);
        else if (d->deref_type == nir_deref_type_cast || d->deref_type == nir_deref_type_struct)
            uniform = isUniformSlot(d->parent.ssa, memo);
        else if (d->deref_type == nir_deref_type_array || d->deref_type == nir_deref_type_ptr_as_array)
            uniform = isUniformSlot(d->parent.ssa, memo) && isUniformSlot(d->arr.index.ssa, memo);
        break;
    }
    case nir_instr_type_intrinsic: {
        auto *intr = nir_instr_as_intrinsic(instr);
        if (intr->intrinsic == nir_intrinsic_load_push_constant || intr->intrinsic == nir_intrinsic_load_ubo ||
            intr->intrinsic == nir_intrinsic_load_constant) {
            uniform = true;
            for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i)
                if (!isUniformSlot(intr->src[i].ssa, memo)) {
                    uniform = false;
                    break;
                }
        } else if (intr->intrinsic == nir_intrinsic_load_deref &&
                   (nir_intrinsic_access(intr) & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) == (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) {
            uniform = isUniformSlot(intr->src[0].ssa, memo);
        }
        break;
    }
    case nir_instr_type_alu: {
        auto *alu = nir_instr_as_alu(instr);
        uniform = true;
        for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
            if (!isUniformSlot(alu->src[i].src.ssa, memo)) {
                uniform = false;
                break;
            }
        break;
    }
    default:
        break;
    }
    memo[def] = uniform;
    return uniform;
}

nir_def *descriptor(nir_builder *b, nir_def *slot) {
    return nir_bindless_resource_ir3(b, 32, slot, .desc_set = 0, .access = fromRecord(slot) ? ACCESS_CAN_SPECULATE : gl_access_qualifier(0));
}

bool useDescriptors(nir_builder *b, nir_instr *instruction, void *data) {
    auto &memo = *static_cast<std::unordered_map<nir_def *, bool> *>(data);
    b->cursor = nir_before_instr(instruction);
    if (instruction->type == nir_instr_type_tex) {
        auto *tex = nir_instr_as_tex(instruction);
        bool progress = false;
        for (unsigned i = 0; i < tex->num_srcs; ++i) {
            const auto kind = tex->src[i].src_type;
            if (kind != nir_tex_src_texture_heap_offset && kind != nir_tex_src_sampler_heap_offset) continue;
            if (isUniformSlot(tex->src[i].src.ssa, memo)) {
                if (kind == nir_tex_src_texture_heap_offset) tex->texture_non_uniform = false;
                else tex->sampler_non_uniform = false;
            }
            nir_src_rewrite(&tex->src[i].src, descriptor(b, tex->src[i].src.ssa));
            tex->src[i].src_type = kind == nir_tex_src_texture_heap_offset ? nir_tex_src_texture_handle : nir_tex_src_sampler_handle;
            progress = true;
        }
        return progress;
    }
    if (instruction->type != nir_instr_type_intrinsic) return false;
    auto *image = nir_instr_as_intrinsic(instruction);
    switch (image->intrinsic) {
    case nir_intrinsic_image_heap_load: case nir_intrinsic_image_heap_sparse_load: case nir_intrinsic_image_heap_store: case nir_intrinsic_image_heap_atomic:
    case nir_intrinsic_image_heap_atomic_swap:
        if (isUniformSlot(image->src[0].ssa, memo))
            nir_intrinsic_set_access(image, gl_access_qualifier(nir_intrinsic_access(image) & ~ACCESS_NON_UNIFORM));
        nir_rewrite_image_intrinsic(image, descriptor(b, image->src[0].ssa), nir_image_intrinsic_type_bindless);
        return true;
    case nir_intrinsic_image_load: case nir_intrinsic_image_store:         // of an attachment
        nir_rewrite_image_intrinsic(image, nir_bindless_resource_ir3(b, 32, image->src[0].ssa, .desc_set = shader::attachmentSet), nir_image_intrinsic_type_bindless);
        return true;
    default: return false;
    }
}

// Subgroup/quad communication, lane queries, or subgroup barriers must stay aligned with threadsize_base
// so splitWaves() and hardware wave width never diverge on double-threadsize GPUs (A7XX).
// 跳过含 ray_query、copy_deref 或函数调用的计算着色器，避免在 tu_compile_nir 前置 pass 之前提前降级 global deref。
bool canEarlyLowerComputeGlobal(const nir_shader *shader) {
    if (!shader || shader->info.internal) return false;
    nir_foreach_function_impl(impl, shader) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type == nir_instr_type_call) return false;
                if (instr->type != nir_instr_type_intrinsic) continue;
                switch (nir_instr_as_intrinsic(instr)->intrinsic) {
                case nir_intrinsic_copy_deref:
                case nir_intrinsic_rq_initialize:
                case nir_intrinsic_rq_load:
                    return false;
                default:
                    break;
                }
            }
        }
    }
    return true;
}

bool usesSubgroupOps(const nir_shader *shader) {
    nir_foreach_function_impl(impl, shader) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                const auto *i = nir_instr_as_intrinsic(instr);
                if (i->intrinsic == nir_intrinsic_load_subgroup_invocation || i->intrinsic == nir_intrinsic_load_subgroup_size ||
                    nir_intrinsic_has_semantic(i, NIR_INTRINSIC_SUBGROUP))
                    return true;
                if (i->intrinsic == nir_intrinsic_barrier &&
                    (nir_intrinsic_execution_scope(i) == SCOPE_SUBGROUP || nir_intrinsic_memory_scope(i) == SCOPE_SUBGROUP))
                    return true;
            }
        }
    }
    return false;
}

struct Compiled {
    tu_shader *stages[MESA_SHADER_STAGES]{};
    bool failed;

    // Consumes the shaders. THREADS are the most that a threadgroup of variable size may have.
    Compiled(tu_compiler &compiler, nir_shader **shaders, const tu_shader_key *keys, uint32_t pushConstantBytes, unsigned threads) {
        tu_pipeline_layout layout{};
        layout.push_constant_size = pushConstantBytes;
        VkPipelineCreationFeedback feedback[MESA_SHADER_STAGES]{};
        compiler.ir3->max_variable_workgroup_size = threads;
        failed = tu_compile_nir(&compiler, shaders, keys, &layout, nullptr, false, stages, nullptr, feedback) != VK_SUCCESS;
    }
    void free(tu_compiler &compiler) const {
        for (auto *s : stages)
            if (s) tu_shader_free(s, compiler.alloc);
    }
    // The accesses to private memory, for want of registers or not, of a compute function that a smaller threadgroup gives more registers.
    unsigned spills() const { return stages[MESA_SHADER_COMPUTE]->variant->has_barrier ? privateAccesses() : 0; }
    unsigned privateAccesses() const {
        unsigned sum = 0;
        for (auto *s : stages)
            if (s) sum += s->variant->info.ldp_count + s->variant->info.stp_count;
        return sum;
    }
};

}  // namespace

unsigned CodeGenerator::generate(std::vector<nir_shader *> shaders, const shader::CompileKey &key, unsigned maxTotalThreads, shader::CompiledStage &stage, std::vector<uint8_t> &code) {
    auto &compiler = state->compiler;
    nir_shader *nir[MESA_SHADER_STAGES]{};
    tu_shader_key keys[MESA_SHADER_STAGES]{};
    const unsigned most = maxTotalThreads ? std::min(maxTotalThreads, shader::mostThreads) : shader::mostThreads;
    const unsigned requestedWidth = stage.threadExecutionWidth;
    const unsigned baseWidth = state->info.threadsize_base;
    const unsigned doubleWidth = baseWidth * 2;
    for (auto *s : shaders) {
        const auto which = s->info.stage;
        nir[which] = s;
        auto &k = keys[which];
        const bool knowsViews = which != MESA_SHADER_FRAGMENT || BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_VIEW_INDEX);
        if (key.amplification > 1 && knowsViews) k.multiview_mask = (1u << key.amplification) - 1;
        if (which == MESA_SHADER_FRAGMENT) {           // as Turnip fills it for dynamic rendering with colour input attachments only
            k.dynamic_renderpass = true;
            k.read_only_input_attachments = uint16_t(~BITFIELD_MASK(TU_DYN_INPUT_ATT_OFFSET + MAX_RTS));
        }
        const unsigned fixedWorkgroup = (which == MESA_SHADER_COMPUTE && !s->info.workgroup_size_variable)
            ? s->info.workgroup_size[0] * s->info.workgroup_size[1] * s->info.workgroup_size[2]
            : 0;
        const bool lockSingleWave = requestedWidth || usesSubgroupOps(s) ||
            (which == MESA_SHADER_COMPUTE && (most % doubleWidth != 0 || (fixedWorkgroup && fixedWorkgroup % doubleWidth != 0)));
        if (lockSingleWave) {
            // A7XX supports_double_threadsize=true 时不指定 requiredSubgroupSize 会使 real_wavesize=IR3_SINGLE_OR_DOUBLE，
            // 导致 splitWaves(64, 32) 与 ir3 实际选出的 128-wide wave 错配；仅对使用 subgroup/simdgroup 或非双倍波宽对齐的着色器锁定 threadsize_base (64)。
            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupInfo = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                .requiredSubgroupSize = baseWidth,
            };
            tu_shader_key_subgroup_size(&k, false, true, &subgroupInfo, &compiler);
        } else {
            // 普通不含 subgroup 通信的着色器允许 IR3_SINGLE_OR_DOUBLE，让 ir3 自动选择 64/128-wide 并在编译后回填实际 subgroup_size。
            tu_shader_key_subgroup_size(&k, false, false, nullptr, &compiler);
        }
        const unsigned width = baseWidth * (k.real_wavesize == IR3_DOUBLE_ONLY ? 2 : 1);
        s->info.api_subgroup_size = k.real_wavesize == IR3_SINGLE_OR_DOUBLE ? 0 : width;
        s->info.min_subgroup_size = width;
        s->info.max_subgroup_size = k.real_wavesize == IR3_SINGLE_OR_DOUBLE ? doubleWidth : width;
        if (requestedWidth) splitWaves(s, width, requestedWidth);
        if (which == MESA_SHADER_COMPUTE) orderThreads(s);
        nir_divergence_analysis(s);
        std::unordered_map<nir_def *, bool> uniformMemo;
        NIR_PASS(_, s, nir_shader_instructions_pass, useDescriptors, nir_metadata_control_flow, &uniformMemo);
        tu_preprocess_nir(&compiler, s, &k);
        if (which == MESA_SHADER_COMPUTE) {
            const char *disableOptEnv = std::getenv("TURNIP_DISABLE_COMPUTE_OPT");
            const bool disableComputeOpt =
                (key.optDisableFlags & shader::optDisableComputeOpt) != 0u ||
                (disableOptEnv && disableOptEnv[0] == '1');
            if (!disableComputeOpt && canEarlyLowerComputeGlobal(s)) {
                NIR_PASS(_, s, nir_convert_address_format, nir_var_mem_global,
                         nir_address_format_64bit_global,
                         nir_address_format_64bit_global_32bit_offset);
                NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_global,
                         nir_address_format_64bit_global_32bit_offset);
                optimizeComputeNir(s, key, stage);
            }
        }
    }

    // All waves of a threadgroup that has barriers are on the core at once: with 1024 threads each has 12 registers, with 256 the 48 that code
    // can name. What does not fit goes to private memory, which is many times slower. So a function that leaves the limit open and does not
    // fit gets the registers it needs, and its limit is the threads that leaves room for. The driver compiles it again for a program that
    // dispatches more all the same.
    nir_shader *&compute = nir[MESA_SHADER_COMPUTE];
    const char *disableLowOccEnv = std::getenv("TURNIP_DISABLE_CS_SINGLE_LOW_OCC");
    const bool allowLowOccRetry = (key.optDisableFlags & shader::optDisableCsSingleLowOcc) == 0u &&
                                  !(disableLowOccEnv && disableLowOccEnv[0] == '1') &&
                                  compute && keys[MESA_SHADER_COMPUTE].real_wavesize == IR3_SINGLE_OR_DOUBLE;
    nir_shader *spare = compute && compute->info.workgroup_size_variable && !maxTotalThreads ? nir_shader_clone(nullptr, compute) : nullptr;
    nir_shader *lowOccSpare = allowLowOccRetry ? nir_shader_clone(nullptr, compute) : nullptr;
    const uint32_t pushConstantBytes = shader::pushConstantBytes(key.takesCommands || key.amplification > 1);
    unsigned bestThreads = most;
    Compiled best(compiler, nir, keys, pushConstantBytes, bestThreads);
    if (spare && (best.failed || best.spills())) {
        compute = std::exchange(spare, nullptr);
        Compiled roomy(compiler, nir, keys, pushConstantBytes, 256);
        if (!roomy.failed && (best.failed || roomy.spills() < best.spills())) {
            std::swap(best, roomy);
            bestThreads = 256;
        }
        roomy.free(compiler);
    }
    ralloc_free(spare);

    // 当 IR3_SINGLE_OR_DOUBLE 选了 wave=128 但存在 spill 或 max_waves <= 4 时，尝试 wave=64 以翻倍并发度或消除 spill。
    if (lowOccSpare && !best.failed && best.stages[MESA_SHADER_COMPUTE]) {
        const auto *v = best.stages[MESA_SHADER_COMPUTE]->variant;
        if (v->info.double_threadsize && (v->pvtmem_size > 0u || v->info.max_waves <= 4u)) {
            nir_shader *singleNir[MESA_SHADER_STAGES]{};
            tu_shader_key singleKeys[MESA_SHADER_STAGES]{};
            singleNir[MESA_SHADER_COMPUTE] = std::exchange(lowOccSpare, nullptr);
            singleKeys[MESA_SHADER_COMPUTE] = keys[MESA_SHADER_COMPUTE];
            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupInfo = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                .requiredSubgroupSize = baseWidth,
            };
            tu_shader_key_subgroup_size(&singleKeys[MESA_SHADER_COMPUTE], false, true, &subgroupInfo, &compiler);
            singleNir[MESA_SHADER_COMPUTE]->info.api_subgroup_size = baseWidth;
            singleNir[MESA_SHADER_COMPUTE]->info.min_subgroup_size = baseWidth;
            singleNir[MESA_SHADER_COMPUTE]->info.max_subgroup_size = baseWidth;
            Compiled single(compiler, singleNir, singleKeys, pushConstantBytes, bestThreads);
            if (!single.failed && single.stages[MESA_SHADER_COMPUTE]) {
                const auto *v2 = single.stages[MESA_SHADER_COMPUTE]->variant;
                const bool betterSpill = v2->pvtmem_size < v->pvtmem_size;
                const bool betterOcc = v2->pvtmem_size <= v->pvtmem_size && v->info.max_waves <= 4u &&
                                       v2->info.max_waves >= v->info.max_waves * 2u;
                if (betterSpill || betterOcc) std::swap(best, single);
            }
            single.free(compiler);
        }
    }
    ralloc_free(lowOccSpare);

    unsigned written = 0;
    unsigned actualWidth = requestedWidth;
    for (auto *s : best.stages) {
        if (!s) continue;
        if (!best.failed) {
            // The GPU tests early, as if the function wrote no memory, but not by the LRZ buffer: that has the depth of draws to come, and
            // would leave out fragments that a later one covers.
            if (stage.testsFirst && s->variant->type == MESA_SHADER_FRAGMENT) s->fs.lrz = {uint32_t(TU_LRZ_FORCE_DISABLE_LRZ), false};
            blob bytes;
            blob_init(&bytes);
            tu_shader_write(s, &bytes);
            stage.codeBytes[written++] = bytes.size;
            code.insert(code.end(), bytes.data, bytes.data + bytes.size);
            blob_finish(&bytes);
            if (!requestedWidth && s->variant->info.subgroup_size)
                actualWidth = actualWidth ? std::min<unsigned>(actualWidth, s->variant->info.subgroup_size) : s->variant->info.subgroup_size;
            if (s->variant->type == MESA_SHADER_COMPUTE) {
                stage.maxTotalThreads = s->variant->has_barrier ? std::min<unsigned>(most, s->variant->info.max_waves * s->variant->info.subgroup_size) : most;
                if (s->variant->has_barrier) stage.tpgSpecFlags |= shader::tpgSpecHasBarrier;
                if (s->variant->pvtmem_size > 0u || best.privateAccesses() > 0u) stage.tpgSpecFlags |= shader::tpgSpecHasSpills;
                stage.ir3Regs = uint16_t(s->variant->info.max_reg >= 0 ? s->variant->info.max_reg + 1 : 0);
                stage.ir3Instrs = uint16_t(std::min<unsigned>(s->variant->instrlen, UINT16_MAX));
                stage.ir3MaxWaves = uint8_t(std::min<unsigned>(s->variant->info.max_waves, UINT8_MAX));
                stage.ir3PvtBytes = uint16_t(std::min<unsigned>(s->variant->pvtmem_size, UINT16_MAX));
            }
        }
    }
    if (!best.failed) stage.threadExecutionWidth = actualWidth ? actualWidth : baseWidth;
    const unsigned accesses = best.failed ? 0 : best.privateAccesses();
    const auto *kernel = best.failed ? nullptr : best.stages[MESA_SHADER_COMPUTE];
    const bool asksTurnip = kernel && kernel->variant->const_state->num_driver_params;
    best.free(compiler);
    if (best.failed) throw Refusal("The GPU's compiler does not take this function");
    if (asksTurnip && key.takesCommands) throw Refusal("The function asks about its dispatch what a command does not say");
    return accesses;
}

}  // namespace compiler
