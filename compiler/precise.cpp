// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "precise.h"

#include <cmath>
#include <initializer_list>
#include <iterator>
#include <utility>

namespace compiler::precise {
namespace {

nir_def *polynomial(nir_builder *b, nir_def *x, std::initializer_list<double> highToLow) {
    nir_def *sum = nullptr;
    for (double k : highToLow) sum = sum ? nir_fadd_imm(b, nir_fmul(b, sum, x), k) : nir_imm_float(b, k);
    return sum;
}

nir_def *exponentAndMantissa(nir_builder *b, nir_def *x) { return nir_iand_imm(b, x, 0x7fffffff); }
nir_def *signOf(nir_builder *b, nir_def *x) { return nir_iand_imm(b, x, 0x80000000); }

// Whether |x| is in [2^LOWEST, 2^END). A product from 2^-76 on, of factors from 2^-102, does not lose the last places of its parts.
nir_def *within(nir_builder *b, nir_def *x, int lowest, int end) {
    return nir_ult_imm(b, nir_iadd_imm(b, exponentAndMantissa(b, x), -((lowest + 127ll) << 23)), uint32_t(end - lowest) << 23);
}

// A product, and what its rounding left out: T. J. Dekker, A floating-point technique for extending the available precision, 1971.
struct Pair {
    nir_def *high, *low;
};
Pair product(nir_builder *b, nir_def *x, nir_def *y) {
    nir_def *p = nir_fmul(b, x, y), *x1 = nir_iand_imm(b, x, 0xfffff000), *x2 = nir_fsub(b, x, x1), *y1 = nir_iand_imm(b, y, 0xfffff000), *y2 = nir_fsub(b, y, y1);
    nir_def *rest = nir_fadd(b, nir_fsub(b, nir_fmul(b, x1, y1), p), nir_fmul(b, x1, y2));
    return {p, nir_fadd(b, nir_fadd(b, rest, nir_fmul(b, x2, y1)), nir_fmul(b, x2, y2))};
}
nir_def *less(nir_builder *b, nir_def *x, Pair p) { return nir_fsub(b, nir_fsub(b, x, p.high), p.low); }

// BASE to the x. The hardware's power of two is exact enough of less than one: WHOLE halvings of the result are taken off before, in two steps.
nir_def *power(nir_builder *b, nir_def *x, double base, double high) {
    const double perHalving = std::log(2.0) / std::log(base);
    nir_def *bounded = nir_fmin(b, nir_fmax(b, x, nir_imm_float(b, -160 * perHalving)), nir_imm_float(b, 130 * perHalving));
    nir_def *whole = nir_fround_even(b, nir_fmul_imm(b, bounded, 1 / perHalving));
    nir_def *rest = nir_fsub(b, nir_fsub(b, bounded, nir_fmul_imm(b, whole, high)), nir_fmul_imm(b, whole, perHalving - high));
    nir_def *result = nir_ldexp(b, nir_fexp2(b, nir_fmul_imm(b, rest, 1 / perHalving)), nir_f2i32(b, whole));
    return nir_bcsel(b, nir_fneu(b, x, x), x, result);
}

// Sine and cosine of QUADRANT quarter turns and r radians, at most an eighth of a turn. The polynomials are those of S. L. Moshier's Cephes.
Wave waveInQuadrant(nir_builder *b, nir_def *r, nir_def *quadrant) {
    nir_def *z = nir_fmul(b, r, r);
    nir_def *sine = nir_fadd(b, r, nir_fmul(b, nir_fmul(b, r, z), polynomial(b, z, {-1.9515295891e-4, 8.3321608736e-3, -1.6666654611e-1})));
    nir_def *rest = nir_fmul(b, nir_fmul(b, z, z), polynomial(b, z, {2.443315711809948e-5, -1.388731625493765e-3, 4.166664568298827e-2}));
    nir_def *cosine = nir_fadd(b, nir_fsub_imm(b, 1, nir_fmul_imm(b, z, 0.5)), rest), *odd = nir_i2b(b, nir_iand_imm(b, quadrant, 1));
    nir_def *sineSign = nir_ishl_imm(b, nir_iand_imm(b, quadrant, 2), 30), *cosineSign = nir_ishl_imm(b, nir_iand_imm(b, nir_iadd_imm(b, quadrant, 1), 2), 30);
    return {nir_ixor(b, nir_bcsel(b, odd, cosine, sine), sineSign), nir_ixor(b, nir_bcsel(b, odd, sine, cosine), cosineSign)};
}

}  // namespace

nir_def *quotientScale(nir_builder *b, nir_def *greater) { return nir_bcsel(b, nir_fge_imm(b, greater, 0x1p100), nir_imm_float(b, 0x1p-28), nir_imm_float(b, 1)); }

nir_def *divide(nir_builder *b, nir_def *x, nir_def *y) {
    Exact exact(b);
    if (x->bit_size == 16) return nir_f2f16_rtne(b, nir_fdiv(b, nir_f2f32(b, x), nir_f2f32(b, y)));
    // A subnormal is its bits times 2^-149. Normalize those bits before frexp so neither the reciprocal nor product() loses places.
    auto split = [&](nir_def *v) {
        nir_def *m = exponentAndMantissa(b, v), *tiny = nir_ult_imm(b, m, 1 << 23);
        m = nir_bcsel(b, tiny, nir_u2f32(b, m), m);
        nir_def *e = nir_frexp_exp(b, m);
        return std::pair{nir_frexp_sig(b, m), nir_bcsel(b, tiny, nir_iadd_imm(b, e, -149), e)};
    };
    auto [n, en] = split(x);
    auto [d, ed] = split(y);
    // The leading bit supplies one biased exponent unit. Count in units of the last bit, at least 2^-149.
    // A shift of -2 already rounds every ratio of significands (< 2) to zero.
    nir_def *delta = nir_isub(b, en, ed);
    nir_def *exponent = nir_imax_imm(b, nir_isub(b, nir_iadd_imm(b, delta, 126), nir_b2i32(b, nir_flt(b, n, d))), 0);
    n = nir_ldexp(b, n, nir_imax_imm(b, nir_isub(b, nir_iadd_imm(b, delta, 149), exponent), -2));
    nir_def *inverse = nir_frcp(b, d), *q = nir_fmul(b, n, inverse);
    nir_def *closer = nir_fadd(b, q, nir_fmul(b, less(b, n, product(b, q, d)), inverse));
    nir_def *whole = nir_fround_even(b, closer), *bits = nir_f2u32(b, whole);
    // Comparing the remainder with half the divisor avoids rounding a correction onto a midpoint.
    nir_def *rest = less(b, n, product(b, whole, d)), *size = nir_fabs(b, rest), *half = nir_fmul_imm(b, d, 0.5);
    nir_def *tie = nir_iand(b, nir_feq(b, size, half), nir_i2b(b, nir_iand_imm(b, bits, 1)));
    nir_def *step = nir_bcsel(b, nir_flt_imm(b, rest, 0), nir_imm_int(b, -1), nir_imm_int(b, 1));
    bits = nir_bcsel(b, nir_ior(b, nir_flt(b, half, size), tie), nir_iadd(b, bits, step), bits);
    bits = nir_bcsel(b, nir_uge_imm(b, exponent, 254), nir_imm_float(b, INFINITY), nir_iadd(b, nir_ishl_imm(b, exponent, 23), bits));
    return nir_ixor(b, nir_bcsel(b, within(b, q, -126, 128), bits, q), signOf(b, nir_ixor(b, x, y)));
}

nir_def *squareRoot(nir_builder *b, nir_def *x) {
    Exact exact(b);
    nir_def *root = nir_fsqrt(b, x), *closer = nir_fadd(b, root, nir_fmul(b, less(b, x, product(b, root, root)), nir_fmul_imm(b, nir_frcp(b, root), 0.5)));
    return nir_bcsel(b, nir_iand(b, within(b, x, -76, 100), nir_fgt_imm(b, x, 0)), closer, root);
}

nir_def *remainder(nir_builder *b, nir_def *x, nir_def *y) {
    // Leave the leading bit in the significand. Finite exponents then run from 0 (including subnormals) through 254 - 1.
    auto exponent = [&](nir_def *v) { return nir_imax_imm(b, nir_iadd_imm(b, nir_ushr_imm(b, v, 23), -1), 0); };
    nir_def *n = exponentAndMantissa(b, x), *d = exponentAndMantissa(b, y), *en = exponent(n), *ed = exponent(d);
    nir_def *divisor = nir_umax_imm(b, nir_isub(b, d, nir_ishl_imm(b, ed, 23)), 1), *delta = nir_isub(b, en, ed);
    // Reduce by multiples of the divisor scaled by powers of 256. A 24-bit residue leaves eight bits free in a word.
    nir_def *significand = nir_isub(b, n, nir_ishl_imm(b, en, 23));
    auto *residue = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_UINT, x->num_components), "residue");
    auto *counter = nir_local_variable_create(b->impl, glsl_uint_type(), "shift");
    const unsigned mask = nir_component_mask(x->num_components);
    nir_store_var(b, residue, nir_umod(b, nir_ishl(b, significand, nir_iand_imm(b, delta, 7)), divisor), mask);
    nir_store_var(b, counter, nir_imm_int(b, 8), 1);

    // As in Translator::repeatWhile, the function is still unstructured until nir_lower_goto_ifs.
    nir_block *again = nir_block_create(b->impl), *body = nir_block_create(b->impl), *after = nir_block_create(b->impl);
    for (auto *block : {again, body, after}) {
        exec_list_push_tail(&b->impl->body, &block->cf_node.node);
        exec_list_push_tail(&b->impl->cf_tree_order, &block->cf_tree_order);
        block->cf_node.parent = &b->impl->cf_node;
    }
    nir_goto(b, again);
    b->cursor = nir_after_block(again);
    nir_def *i = nir_load_var(b, counter), *active = nir_ige(b, delta, i);
    nir_goto_if(b, body, nir_bany(b, active), after);
    b->cursor = nir_after_block(body);
    nir_def *before = nir_load_var(b, residue);
    nir_store_var(b, residue, nir_bcsel(b, active, nir_umod(b, nir_ishl_imm(b, before, 8), divisor), before), mask);
    nir_store_var(b, counter, nir_iadd_imm(b, i, 8), 1);
    nir_goto(b, again);
    b->cursor = nir_after_block(after);

    nir_def *rest = nir_load_var(b, residue);
    nir_def *shift = nir_umin(b, ed, nir_isub_imm(b, 23, nir_ufind_msb(b, rest)));
    nir_def *bits = nir_iadd(b, nir_ishl_imm(b, nir_isub(b, ed, shift), 23), nir_ishl(b, rest, shift));
    bits = nir_bcsel(b, nir_ieq_imm(b, rest, 0), nir_imm_int(b, 0), bits);
    nir_def *result = nir_bcsel(b, nir_ult(b, n, d), x, nir_ior(b, bits, signOf(b, x)));
    nir_def *invalid = nir_ior(b, nir_uge_imm(b, n, 0x7f800000), nir_ior(b, nir_ieq_imm(b, d, 0), nir_uge_imm(b, d, 0x7f800001)));
    return nir_bcsel(b, invalid, nir_imm_float(b, NAN), result);
}

// Exact where the quotient is below 2^23.
static nir_def *smallRemainder(nir_builder *b, nir_def *x, nir_def *y) {
    Exact exact(b);
    nir_def *n = nir_fabs(b, x), *d = nir_fabs(b, y), *rest = less(b, n, product(b, nir_ftrunc(b, nir_fdiv(b, n, d)), d));
    rest = nir_bcsel(b, nir_flt_imm(b, rest, 0), nir_fadd(b, rest, d), rest);
    rest = nir_bcsel(b, nir_fge(b, rest, d), nir_fsub(b, rest, d), rest);
    return nir_ior(b, nir_bcsel(b, nir_flt(b, n, d), n, rest), signOf(b, x));
}

nir_def *halfRemainder(nir_builder *b, nir_def *x, nir_def *y) {
    Exact exact(b);
    // Finite half magnitudes are below 2^16 and nonzero ones at least 2^-24. Reduce in two steps so each quotient is below 2^20.
    nir_def *d = nir_f2f32(b, y);
    nir_def *rest = smallRemainder(b, nir_f2f32(b, x), nir_fmul_imm(b, d, 0x1p20));
    return nir_f2f16_rtne(b, smallRemainder(b, rest, d));
}

// A bfloat significand is an eight-bit integer times a power of two. Even a float quotient can overflow before truncation.
nir_def *bfloatRemainder(nir_builder *b, nir_def *x, nir_def *y) {
    auto magnitude = [&](nir_def *v) { return nir_iand_imm(b, nir_u2u32(b, v), 0x7fff); };
    // Subtracting one less than the biased exponent leaves the implicit bit in place, including its absence in subnormals.
    auto exponent = [&](nir_def *v) { return nir_imax_imm(b, nir_iadd_imm(b, nir_ushr_imm(b, v, 7), -1), 0); };
    auto significand = [&](nir_def *v, nir_def *e) { return nir_isub(b, v, nir_ishl_imm(b, e, 7)); };
    nir_def *n = magnitude(x), *d = magnitude(y), *en = exponent(n), *ed = exponent(d);
    nir_def *divisor = nir_umax_imm(b, significand(d, ed), 1), *delta = nir_iand_imm(b, nir_isub(b, en, ed), 255);

    // For delta = 8h + l, reduce (2^h)^8 * 2^l modulo the divisor. A fourth power of an eight-bit residue fits in 32 bits.
    nir_def *power = nir_umod(b, nir_ishl(b, nir_imm_int(b, 1), nir_ushr_imm(b, delta, 3)), divisor);
    nir_def *square = nir_imul(b, power, power);
    nir_def *fourth = nir_umod(b, nir_imul(b, square, square), divisor);
    nir_def *scaled = nir_imul(b, nir_imul(b, fourth, fourth), significand(n, en));
    nir_def *rest = nir_umod(b, nir_ishl(b, scaled, nir_iand_imm(b, delta, 7)), divisor);

    // Normalize down to the least exponent. The leading bit adds one to the exponent unless the result is subnormal.
    nir_def *shift = nir_umin(b, ed, nir_isub_imm(b, 7, nir_ufind_msb(b, rest)));
    nir_def *bits = nir_iadd(b, nir_ishl_imm(b, nir_isub(b, ed, shift), 7), nir_ishl(b, rest, shift));
    bits = nir_bcsel(b, nir_ieq_imm(b, rest, 0), nir_imm_int(b, 0), bits);
    nir_def *result = nir_bcsel(b, nir_ult(b, n, d), x, nir_ior(b, nir_iand_imm(b, x, 0x8000), nir_u2u16(b, bits)));
    nir_def *invalid = nir_ior(b, nir_uge_imm(b, n, 0x7f80), nir_ior(b, nir_ieq_imm(b, d, 0), nir_uge_imm(b, d, 0x7f81)));
    return nir_bcsel(b, invalid, nir_imm_intN_t(b, 0x7fc0, 16), result);
}

nir_def *exponential(nir_builder *b, nir_def *x) {
    Exact exact(b);
    return power(b, x, M_E, 0x1.62ep-1);
}
nir_def *powerOfTen(nir_builder *b, nir_def *x) {
    Exact exact(b);
    return power(b, x, 10, 0x1.344p-2);
}

// Two to the y log2(x), with the logarithm and the product in twice the precision.
nir_def *powerOfMagnitude(nir_builder *b, nir_def *x, nir_def *y) {
    Exact exact(b);
    // x is m times a power of two, with m between the roots of a half and of two.
    x = exponentAndMantissa(b, x);
    nir_def *exponent = nir_ishr_imm(b, nir_iadd_imm(b, x, -0x3f3504f3), 23), *m = nir_isub(b, x, nir_ishl_imm(b, exponent, 23));
    // ln(m) = 2 (s + s^3 / 3 + s^5 / 5 + ...) of s = (m - 1) / (m + 1).
    nir_def *n = nir_fadd_imm(b, m, -1), *d = nir_fadd_imm(b, m, 1), *lost = nir_fsub(b, m, nir_fadd_imm(b, d, -1)), *inverse = nir_frcp(b, d);
    nir_def *s = nir_fmul(b, n, inverse), *correction = nir_fmul(b, nir_fsub(b, less(b, n, product(b, s, d)), nir_fmul(b, s, lost)), inverse);
    nir_def *z = nir_fmul(b, s, s), *tail = nir_fmul(b, nir_fmul(b, s, z), polynomial(b, z, {2.0 / 11, 2.0 / 9, 2.0 / 7, 2.0 / 5, 2.0 / 3}));
    constexpr double perLog = 2 * M_LOG2E;
    const Pair leading = product(b, s, nir_imm_float(b, perLog));
    nir_def *rest = nir_fadd(b, nir_fadd(b, leading.low, nir_fmul_imm(b, s, perLog - float(perLog))), nir_fadd(b, nir_fmul_imm(b, correction, perLog), nir_fmul_imm(b, tail, M_LOG2E)));
    nir_def *e = nir_i2f32(b, exponent), *log = nir_fadd(b, e, leading.high);
    rest = nir_fadd(b, nir_fsub(b, leading.high, nir_fsub(b, log, e)), rest);

    const Pair scaled = product(b, y, log);
    nir_def *bounded = nir_fmin(b, nir_fmax(b, scaled.high, nir_imm_float(b, -160)), nir_imm_float(b, 130)), *whole = nir_fround_even(b, bounded);
    nir_def *low = nir_bcsel(b, nir_feq(b, bounded, scaled.high), nir_fadd(b, scaled.low, nir_fmul(b, y, rest)), nir_imm_float(b, 0));
    // The hardware's power of two is not exact enough for whole numbers to have whole squares and cubes. This is 2^r - 1 over r.
    nir_def *r = nir_fadd(b, nir_fsub(b, bounded, whole), low);
    nir_def *slope = polynomial(b, r, {1.5195480e-5, 1.5467514e-4, 1.3333944e-3, 9.6180355e-3, 5.5504102e-2, 0.24022651, M_LN2});
    nir_def *result = nir_ldexp(b, nir_fadd_imm(b, nir_fmul(b, r, slope), 1), nir_f2i32(b, whole));
    nir_def *ordinary = nir_iand(b, nir_ult_imm(b, nir_iadd_imm(b, x, -(1 << 23)), 254u << 23), nir_flt_imm(b, nir_fabs(b, y), INFINITY));
    return nir_bcsel(b, nir_feq_imm(b, x, 1), nir_imm_float(b, 1), nir_bcsel(b, ordinary, result, nir_fpow(b, x, y)));
}

// The multiple of a quarter turn is found in integers, with as many digits of 1 / (2 pi) as x needs: M. H. Payne and R. N. Hanek, Radian
// reduction for trigonometric functions, 1983.
Wave wave(nir_builder *b, nir_def *radians) {
    Exact exact(b);
    static constexpr uint32_t inverse[] = {0, 0x28be60db, 0x9391054a, 0x7f09d5f4, 0x7d4d3770, 0x36d8a566, 0x4f10e410};
    nir_def *x = nir_fabs(b, radians), *mantissa = nir_ior_imm(b, nir_ishl_imm(b, x, 8), 0x80000000);
    nir_def *exponent = nir_iadd_imm(b, nir_ushr_imm(b, x, 23), -126), *from = nir_ushr_imm(b, exponent, 5), *shift = nir_iand_imm(b, exponent, 31);
    nir_def *words[3], *digits[4];
    for (unsigned i = 0; i < 4; ++i) {
        digits[i] = nir_imm_int(b, inverse[i]);
        for (unsigned k = 1; k + i < std::size(inverse); ++k) digits[i] = nir_bcsel(b, nir_ieq_imm(b, from, k), nir_imm_int(b, inverse[k + i]), digits[i]);
    }
    for (unsigned i = 0; i < 3; ++i) words[i] = nir_ior(b, nir_ishl(b, digits[i], shift), nir_ushr(b, nir_ushr_imm(b, digits[i + 1], 1), nir_isub_imm(b, 31, shift)));
    nir_def *turns = nir_iadd(b, nir_umul_2x32_64(b, mantissa, words[1]), nir_u2u64(b, nir_umul_high(b, mantissa, words[2])));
    nir_def *high = nir_iadd(b, nir_unpack_64_2x32_split_y(b, turns), nir_imul(b, mantissa, words[0])), *low = nir_unpack_64_2x32_split_x(b, turns);
    nir_def *quadrant = nir_ushr_imm(b, nir_iadd_imm(b, high, 1 << 29), 30);
    high = nir_isub(b, high, nir_ishl_imm(b, quadrant, 30));

    nir_def *negative = nir_ishr_imm(b, high, 31), *size = nir_fadd(b, nir_fmul_imm(b, nir_u2f32(b, nir_ixor(b, high, negative)), 0x1p32), nir_u2f32(b, nir_ixor(b, low, negative)));
    nir_def *r = nir_ixor(b, nir_fmul_imm(b, size, M_PI_2 * 0x1p-62), signOf(b, negative)), *small = nir_flt_imm(b, x, M_PI_4);
    r = nir_bcsel(b, small, x, nir_bcsel(b, nir_flt_imm(b, x, INFINITY), r, nir_imm_float(b, NAN)));
    Wave result = waveInQuadrant(b, r, nir_bcsel(b, small, nir_imm_int(b, 0), quadrant));
    return {nir_ixor(b, result.sine, signOf(b, radians)), result.cosine};
}

Wave waveOfHalfTurns(nir_builder *b, nir_def *halfTurns) {
    Exact exact(b);
    // With 24 significant bits every finite magnitude from 2^24 on is an even integer.
    nir_def *x = nir_bcsel(b, within(b, halfTurns, 24, 128), nir_imm_float(b, 0), nir_fabs(b, halfTurns));
    nir_def *quarters = nir_fround_even(b, nir_fmul_imm(b, x, 2)), *r = nir_fmul_imm(b, nir_fsub(b, x, nir_fmul_imm(b, quarters, 0.5)), M_PI);
    nir_def *whole = nir_fmul_imm(b, nir_ffloor(b, nir_fmul_imm(b, quarters, 0.25)), 4);
    nir_def *quadrant = nir_bcsel(b, nir_fisfinite(b, x), nir_fsub(b, quarters, whole), nir_imm_float(b, 0));
    Wave result = waveInQuadrant(b, r, nir_f2i32(b, quadrant));
    return {nir_ixor(b, result.sine, signOf(b, halfTurns)), result.cosine};
}

}  // namespace compiler::precise
