// SPDX-License-Identifier: BSD-2-Clause-Patent
// Compute NIR 前端优化管线：常量除数特化/反射、只读 global load 提升、LSR、安全局部循环展开、24 位地址乘法与 SFU 下沉。
#pragma once

#include "translator.h"

namespace compiler {

// 在 tu_preprocess_nir 之后、tu_compile_nir 之前对计算着色器 NIR 运行通用安全优化并填充 divParams / tpgSpecFlags 反射信息。
void optimizeComputeNir(nir_shader *nir, const shader::CompileKey &key, shader::CompiledStage &stage);

}  // namespace compiler
