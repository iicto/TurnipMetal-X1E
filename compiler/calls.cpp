// SPDX-License-Identifier: BSD-2-Clause-Patent
// Calls through tables of functions. The GPU has no indirect call, so one is a choice among the functions that are linked in, each inlined
// where it is called.
#include "builtins.h"

#include <algorithm>
#include <llvm/ADT/DenseSet.h>

namespace compiler {

void Translator::dispatch(llvm::ArrayRef<const llvm::Function *> functions, nir_def *handle, llvm::function_ref<void(const llvm::Function &)> then) {
    nir_block *after = block();
    auto search = [&](auto &search, llvm::ArrayRef<const llvm::Function *> among) -> void {
        if (among.size() == 1) {
            then(*among.front());
            nir_goto(&b, after);
            return;
        }
        const auto lower = among.take_front(among.size() / 2), upper = among.drop_front(lower.size());
        nir_block *below = block(), *above = block();
        nir_goto_if(&b, below, nir_ult_imm(&b, handle, handleOf(*upper.front())), above);
        b.cursor = nir_after_block(below);
        search(search, lower);
        b.cursor = nir_after_block(above);
        search(search, upper);
    };
    search(search, functions);
    b.cursor = nir_after_block(after);
}

using TypePairs = llvm::SmallDenseSet<std::pair<const llvm::Type *, const llvm::Type *>>;

// A library's call and its callback can use distinct LLVM types for the same named structure.
static bool sameCallType(const llvm::Type *a, const llvm::Type *b, TypePairs &seen) {
    if (a == b) return true;
    if (a->getTypeID() != b->getTypeID()) return false;
    if (a->isIntegerTy()) return a->getIntegerBitWidth() == b->getIntegerBitWidth();
    if (a->isPointerTy()) return a->getPointerAddressSpace() == b->getPointerAddressSpace();
    if (a->isFunctionTy()) {
        if (a->isFunctionVarArg() != b->isFunctionVarArg()) return false;
    } else if (auto *s = llvm::dyn_cast<llvm::StructType>(a)) {
        auto *t = llvm::cast<llvm::StructType>(b);
        if (s->isOpaque() || t->isOpaque() || s->isPacked() != t->isPacked()) return false;
        if (!seen.insert({a, b}).second) return true;
    } else if (a->isArrayTy()) {
        if (a->getArrayNumElements() != b->getArrayNumElements()) return false;
    } else if (auto *v = llvm::dyn_cast<llvm::VectorType>(a)) {
        if (v->getElementCount() != llvm::cast<llvm::VectorType>(b)->getElementCount()) return false;
    } else return a->isVoidTy() || a->isFloatingPointTy();
    return std::ranges::equal(a->subtypes(), b->subtypes(), [&](auto *x, auto *y) { return sameCallType(x, y, seen); });
}

Value Translator::callThroughTable(const llvm::CallInst &c) {
    std::vector<const llvm::Function *> callable;
    for (auto *f : entry.linked) {
        TypePairs seen;
        if (sameCallType(f->getFunctionType(), c.getFunctionType(), seen)) callable.push_back(f);
    }
    // What nothing can be called from, for want of a function or of the depth that the pipeline allows, is not reached.
    if (callable.empty()) return zero(c.getType());
    if (throughTables > key.deeperCalls) {
        if (key.deeperCalls == shader::endlessCalls) throw Refusal("Calls through tables are more than 64 deep");
        return zero(c.getType());
    }
    std::vector<Value> arguments;
    const unsigned fixed = c.getFunctionType()->getNumParams();
    for (unsigned i = 0; i < fixed; ++i) arguments.push_back(get(c.getArgOperand(i)));
    if (c.getFunctionType()->isVarArg()) arguments.push_back(variableArguments(c, fixed));
    Leaves result;
    if (!c.getType()->isVoidTy()) addLeaves(c.getType(), false, result);
    unsigned at = 0;
    ++throughTables;
    auto outside = std::exchange(calls, {});           // a function may come to itself through a table, for the pipeline limits how often
    dispatch(callable, def(c.getCalledOperand()), [&](const llvm::Function &f) {
        Value value = call(f, arguments);
        at = 0;
        if (!result.empty()) put(value, result, at);
    });
    calls = std::move(outside);
    --throughTables;
    at = 0;
    return result.empty() ? Value{} : take(c.getType(), result, at);
}

static nir_def *entryOf(const Call &c, nir_def *index, uint32_t offset = 0) {
    return nir_iadd(c.b(), c.def(0), nir_u2u64(c.b(), nir_iadd_imm(c.b(), nir_imul_imm(c.b(), nir_u2u32(c.b(), index), sizeof(uint64_t)), offset)));
}
constexpr auto constantMemory = gl_access_qualifier(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

Value tableFunction(const Call &c) {
    return {nir_load_global(c.b(), 1, 32, entryOf(c, c.def(1), sizeof(shader::FunctionTable)), .access = constantMemory, .align_mul = 8)};
}
Value tableSize(const Call &c) {
    return {nir_load_global(c.b(), 1, 32, nir_iadd_imm(c.b(), c.def(0), offsetof(shader::FunctionTable, count)), .access = constantMemory, .align_mul = 8)};
}
Value tableBuffer(const Call &c) { return {nir_load_global(c.b(), 1, 64, entryOf(c, c.def(1)), .align_mul = 8)}; }
Value setTableBuffer(const Call &c) {
    nir_store_global(c.b(), nir_u2u64(c.b(), c.def(1)), entryOf(c, c.def(2)), .align_mul = 8);
    return {};
}

}  // namespace compiler
