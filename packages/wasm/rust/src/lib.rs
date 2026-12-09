#![no_std]

use core::alloc::{GlobalAlloc, Layout};
use core::arch::wasm32::*;
use core::panic::PanicInfo;

// Linear-memory bump allocator with reset. Host code allocates persistent buffers once
// per session, keeping the wasm binary free of std/dlmalloc bloat.
static mut HEAP_PTR: usize = 65536;

extern "C" {
    static __heap_base: u8;
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

struct DummyAlloc;
unsafe impl GlobalAlloc for DummyAlloc {
    unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
        core::ptr::null_mut()
    }
    unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
}

#[global_allocator]
static ALLOC: DummyAlloc = DummyAlloc;

#[no_mangle]
pub extern "C" fn warp_heap_init() -> usize {
    unsafe {
        let base = (&__heap_base as *const u8 as usize + 15) & !15;
        HEAP_PTR = base;
        base
    }
}

#[no_mangle]
pub extern "C" fn warp_alloc(bytes: usize) -> usize {
    unsafe {
        let cur = (HEAP_PTR + 15) & !15;
        let next = (cur + bytes + 15) & !15;
        let cur_pages = core::arch::wasm32::memory_size(0);
        let needed_pages = (next + 65535) / 65536;
        if needed_pages > cur_pages {
            let delta = needed_pages - cur_pages;
            if core::arch::wasm32::memory_grow(0, delta) == usize::MAX {
                return 0;
            }
        }
        HEAP_PTR = next;
        cur
    }
}

#[no_mangle]
pub extern "C" fn warp_heap_reset(mark: usize) {
    unsafe {
        HEAP_PTR = (mark + 15) & !15;
    }
}

#[inline(always)]
fn apply_act(x: f32, act: u32) -> f32 {
    match act {
        1 => {
            if x > 0.0 {
                x
            } else {
                0.0
            }
        }
        2 => {
            let t = (x + 3.0) * (1.0 / 6.0);
            let h = if t < 0.0 {
                0.0
            } else if t > 1.0 {
                1.0
            } else {
                t
            };
            x * h
        }
        3 => {
            // Fast accurate erf approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)
            let z = x * 0.7071067811865475;
            let s = if z < 0.0 { -1.0 } else { 1.0 };
            let a = if z < 0.0 { -z } else { z };
            let t = 1.0 / (1.0 + 0.3275911 * a);
            let poly = t
                * (0.254829592
                    + t * (-0.284496736
                        + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
            let erf_val = s * (1.0 - poly * exp_f32(-a * a));
            0.5 * x * (1.0 + erf_val)
        }
        4 => 1.0 / (1.0 + exp_f32(-x)),
        _ => x,
    }
}

#[inline(always)]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    // Bit-level initial guess followed by Newton iterations; accurate to float
    // precision for the positive variances used by layer normalization.
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fbd_1df5);
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Multiply-add used by every hot SIMD inner loop. The fixed SIMD128 binary keeps
/// deterministic separate multiply+add instructions; the relaxed-SIMD binary emits
/// hardware fused multiply-add where the runtime supports it.
#[inline(always)]
unsafe fn madd_f32x4(a: v128, b: v128, c: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    {
        f32x4_relaxed_madd(a, b, c)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        f32x4_add(c, f32x4_mul(a, b))
    }
}

// Pure no_std fast accurate exp(x) for f32 (max rel error < 1e-6)
#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    if x < -88.0 {
        return 0.0;
    }
    if x > 88.0 {
        return 3.4e38;
    }
    // Range reduction: x = n * ln(2) + r, |r| <= ln(2)/2
    let inv_ln2: f32 = 1.4426950408889634;
    let ln2_hi: f32 = 0.693145751953125;
    let ln2_lo: f32 = 1.428606765330187e-6;
    let nf = x * inv_ln2;
    let n = if nf >= 0.0 {
        (nf + 0.5) as i32
    } else {
        (nf - 0.5) as i32
    };
    let fn_f = n as f32;
    let r = (x - fn_f * ln2_hi) - fn_f * ln2_lo;
    // Degree-5 Taylor polynomial on [-0.347, 0.347]
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let bits = ((n + 127) as u32) << 23;
    p * f32::from_bits(bits)
}

#[inline(always)]
unsafe fn hsum4_f32x4(a: v128, b: v128, c: v128, d: v128) -> v128 {
    let ab_lo = i32x4_shuffle::<0, 4, 1, 5>(a, b);
    let ab_hi = i32x4_shuffle::<2, 6, 3, 7>(a, b);
    let cd_lo = i32x4_shuffle::<0, 4, 1, 5>(c, d);
    let cd_hi = i32x4_shuffle::<2, 6, 3, 7>(c, d);
    let r0 = i32x4_shuffle::<0, 1, 4, 5>(ab_lo, cd_lo);
    let r1 = i32x4_shuffle::<2, 3, 6, 7>(ab_lo, cd_lo);
    let r2 = i32x4_shuffle::<0, 1, 4, 5>(ab_hi, cd_hi);
    let r3 = i32x4_shuffle::<2, 3, 6, 7>(ab_hi, cd_hi);
    f32x4_add(f32x4_add(r0, r1), f32x4_add(r2, r3))
}

#[inline(always)]
unsafe fn hsum_f32x4(v: v128) -> f32 {
    let swap64 = i32x4_shuffle::<2, 3, 0, 1>(v, v);
    let pair = f32x4_add(v, swap64);
    let swap32 = i32x4_shuffle::<1, 0, 3, 2>(pair, pair);
    f32x4_extract_lane::<0>(f32x4_add(pair, swap32))
}

/// Transpose input [batch][in_c][spatial] into [batch][spatial][kp] using
/// 4x4 SIMD tiles. Padding columns are zeroed so reduction lanes can be full.
#[inline(always)]
unsafe fn pack_input_spatial_major_f32(
    inp: *const f32,
    scratch: *mut f32,
    batch: usize,
    in_c: usize,
    spatial: usize,
    kp: usize,
) {
    for b in 0..batch {
        let inp_b = inp.add(b * in_c * spatial);
        let packed_b = scratch.add(b * spatial * kp);
        let mut s = 0usize;
        while s + 4 <= spatial {
            let mut ic = 0usize;
            while ic + 4 <= in_c {
                let a = v128_load(inp_b.add(ic * spatial + s) as *const v128);
                let bv = v128_load(inp_b.add((ic + 1) * spatial + s) as *const v128);
                let c = v128_load(inp_b.add((ic + 2) * spatial + s) as *const v128);
                let d = v128_load(inp_b.add((ic + 3) * spatial + s) as *const v128);
                let ab_lo = i32x4_shuffle::<0, 4, 1, 5>(a, bv);
                let ab_hi = i32x4_shuffle::<2, 6, 3, 7>(a, bv);
                let cd_lo = i32x4_shuffle::<0, 4, 1, 5>(c, d);
                let cd_hi = i32x4_shuffle::<2, 6, 3, 7>(c, d);
                let r0 = i32x4_shuffle::<0, 1, 4, 5>(ab_lo, cd_lo);
                let r1 = i32x4_shuffle::<2, 3, 6, 7>(ab_lo, cd_lo);
                let r2 = i32x4_shuffle::<0, 1, 4, 5>(ab_hi, cd_hi);
                let r3 = i32x4_shuffle::<2, 3, 6, 7>(ab_hi, cd_hi);
                v128_store(packed_b.add(s * kp + ic) as *mut v128, r0);
                v128_store(packed_b.add((s + 1) * kp + ic) as *mut v128, r1);
                v128_store(packed_b.add((s + 2) * kp + ic) as *mut v128, r2);
                v128_store(packed_b.add((s + 3) * kp + ic) as *mut v128, r3);
                ic += 4;
            }
            for ss in s..s + 4 {
                let dst = packed_b.add(ss * kp);
                let mut ic = in_c & !3;
                while ic < in_c {
                    *dst.add(ic) = *inp_b.add(ic * spatial + ss);
                    ic += 1;
                }
                while ic < kp {
                    *dst.add(ic) = 0.0;
                    ic += 1;
                }
            }
            s += 4;
        }
        while s < spatial {
            let dst = packed_b.add(s * kp);
            let mut ic = 0usize;
            while ic < in_c {
                *dst.add(ic) = *inp_b.add(ic * spatial + s);
                ic += 1;
            }
            while ic < kp {
                *dst.add(ic) = 0.0;
                ic += 1;
            }
            s += 1;
        }
    }
}

/// Packed-input 1x1 pointwise Conv2D. `scratch` must hold batch * spatial *
/// ceil(in_c/4)*4 floats. The input is transposed once into [spatial][in_c]
/// panels, after which a 6 output-channel x 2 spatial-position register tile
/// vectorizes the reduction dimension without any per-FMA scalar broadcasts.
#[no_mangle]
pub unsafe extern "C" fn conv1x1_packed_nchw_f32(
    inp: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: usize,
    in_c: usize,
    out_c: usize,
    spatial: usize,
    has_bias: u32,
    act: u32,
    scratch: *mut f32,
) {
    let kp = (in_c + 3) & !3;

    pack_input_spatial_major_f32(inp, scratch, batch, in_c, spatial, kp);

    let k4 = in_c & !3;
    let oc6 = out_c / 6 * 6;
    let sp2 = spatial & !1;

    for b in 0..batch {
        let packed_b = scratch.add(b * spatial * kp);
        let out_b = out.add(b * out_c * spatial);
        let mut oc = 0usize;

        while oc < oc6 {
            let w0 = weight.add(oc * in_c);
            let w1 = w0.add(in_c);
            let w2 = w1.add(in_c);
            let w3 = w2.add(in_c);
            let w4 = w3.add(in_c);
            let w5 = w4.add(in_c);

            let mut s = 0usize;
            while s < sp2 {
                let x0 = packed_b.add(s * kp);
                let x1 = x0.add(kp);
                let mut c00 = f32x4_splat(0.0);
                let mut c01 = c00;
                let mut c10 = c00;
                let mut c11 = c00;
                let mut c20 = c00;
                let mut c21 = c00;
                let mut c30 = c00;
                let mut c31 = c00;
                let mut c40 = c00;
                let mut c41 = c00;
                let mut c50 = c00;
                let mut c51 = c00;

                let mut k = 0usize;
                while k < k4 {
                    let xv0 = v128_load(x0.add(k) as *const v128);
                    let xv1 = v128_load(x1.add(k) as *const v128);
                    let wv = v128_load(w0.add(k) as *const v128);
                    c00 = madd_f32x4(wv, xv0, c00);
                    c01 = madd_f32x4(wv, xv1, c01);
                    let wv1 = v128_load(w1.add(k) as *const v128);
                    c10 = madd_f32x4(wv1, xv0, c10);
                    c11 = madd_f32x4(wv1, xv1, c11);
                    let wv2 = v128_load(w2.add(k) as *const v128);
                    c20 = madd_f32x4(wv2, xv0, c20);
                    c21 = madd_f32x4(wv2, xv1, c21);
                    let wv3 = v128_load(w3.add(k) as *const v128);
                    c30 = madd_f32x4(wv3, xv0, c30);
                    c31 = madd_f32x4(wv3, xv1, c31);
                    let wv4 = v128_load(w4.add(k) as *const v128);
                    c40 = madd_f32x4(wv4, xv0, c40);
                    c41 = madd_f32x4(wv4, xv1, c41);
                    let wv5 = v128_load(w5.add(k) as *const v128);
                    c50 = madd_f32x4(wv5, xv0, c50);
                    c51 = madd_f32x4(wv5, xv1, c51);
                    k += 4;
                }

                // Reduce four output-channel accumulators at once. Besides using
                // fewer shuffle/add steps than scalar horizontal sums, this lets
                // expensive activations (GELU/sigmoid) run as vector epilogues.
                let zero = f32x4_splat(0.0);
                let mut sums03_0 = hsum4_f32x4(c00, c10, c20, c30);
                let mut sums03_1 = hsum4_f32x4(c01, c11, c21, c31);
                let mut sums45_0 = hsum4_f32x4(c40, c50, zero, zero);
                let mut sums45_1 = hsum4_f32x4(c41, c51, zero, zero);

                // Rare non-multiple-of-four input-channel tail. Dense model channels
                // are multiples of four, so this scalar path is almost never taken.
                if k < in_c {
                    let mut r00 = f32x4_extract_lane::<0>(sums03_0);
                    let mut r01 = f32x4_extract_lane::<0>(sums03_1);
                    let mut r10 = f32x4_extract_lane::<1>(sums03_0);
                    let mut r11 = f32x4_extract_lane::<1>(sums03_1);
                    let mut r20 = f32x4_extract_lane::<2>(sums03_0);
                    let mut r21 = f32x4_extract_lane::<2>(sums03_1);
                    let mut r30 = f32x4_extract_lane::<3>(sums03_0);
                    let mut r31 = f32x4_extract_lane::<3>(sums03_1);
                    let mut r40 = f32x4_extract_lane::<0>(sums45_0);
                    let mut r41 = f32x4_extract_lane::<0>(sums45_1);
                    let mut r50 = f32x4_extract_lane::<1>(sums45_0);
                    let mut r51 = f32x4_extract_lane::<1>(sums45_1);
                    while k < in_c {
                        let x0k = *x0.add(k);
                        let x1k = *x1.add(k);
                        r00 += *w0.add(k) * x0k;
                        r01 += *w0.add(k) * x1k;
                        r10 += *w1.add(k) * x0k;
                        r11 += *w1.add(k) * x1k;
                        r20 += *w2.add(k) * x0k;
                        r21 += *w2.add(k) * x1k;
                        r30 += *w3.add(k) * x0k;
                        r31 += *w3.add(k) * x1k;
                        r40 += *w4.add(k) * x0k;
                        r41 += *w4.add(k) * x1k;
                        r50 += *w5.add(k) * x0k;
                        r51 += *w5.add(k) * x1k;
                        k += 1;
                    }
                    sums03_0 = f32x4_replace_lane::<0>(sums03_0, r00);
                    sums03_1 = f32x4_replace_lane::<0>(sums03_1, r01);
                    sums03_0 = f32x4_replace_lane::<1>(sums03_0, r10);
                    sums03_1 = f32x4_replace_lane::<1>(sums03_1, r11);
                    sums03_0 = f32x4_replace_lane::<2>(sums03_0, r20);
                    sums03_1 = f32x4_replace_lane::<2>(sums03_1, r21);
                    sums03_0 = f32x4_replace_lane::<3>(sums03_0, r30);
                    sums03_1 = f32x4_replace_lane::<3>(sums03_1, r31);
                    sums45_0 = f32x4_replace_lane::<0>(sums45_0, r40);
                    sums45_1 = f32x4_replace_lane::<0>(sums45_1, r41);
                    sums45_0 = f32x4_replace_lane::<1>(sums45_0, r50);
                    sums45_1 = f32x4_replace_lane::<1>(sums45_1, r51);
                }

                if has_bias != 0 {
                    let bv03 = v128_load(bias.add(oc) as *const v128);
                    sums03_0 = f32x4_add(sums03_0, bv03);
                    sums03_1 = f32x4_add(sums03_1, bv03);
                    let mut bv45 = f32x4_splat(0.0);
                    bv45 = f32x4_replace_lane::<0>(bv45, *bias.add(oc + 4));
                    bv45 = f32x4_replace_lane::<1>(bv45, *bias.add(oc + 5));
                    sums45_0 = f32x4_add(sums45_0, bv45);
                    sums45_1 = f32x4_add(sums45_1, bv45);
                }

                let act03_0 = apply_act_f32x4(sums03_0, act);
                let act03_1 = apply_act_f32x4(sums03_1, act);
                let act45_0 = apply_act_f32x4(sums45_0, act);
                let act45_1 = apply_act_f32x4(sums45_1, act);
                *out_b.add(oc * spatial + s) = f32x4_extract_lane::<0>(act03_0);
                *out_b.add(oc * spatial + s + 1) = f32x4_extract_lane::<0>(act03_1);
                *out_b.add((oc + 1) * spatial + s) = f32x4_extract_lane::<1>(act03_0);
                *out_b.add((oc + 1) * spatial + s + 1) = f32x4_extract_lane::<1>(act03_1);
                *out_b.add((oc + 2) * spatial + s) = f32x4_extract_lane::<2>(act03_0);
                *out_b.add((oc + 2) * spatial + s + 1) = f32x4_extract_lane::<2>(act03_1);
                *out_b.add((oc + 3) * spatial + s) = f32x4_extract_lane::<3>(act03_0);
                *out_b.add((oc + 3) * spatial + s + 1) = f32x4_extract_lane::<3>(act03_1);
                *out_b.add((oc + 4) * spatial + s) = f32x4_extract_lane::<0>(act45_0);
                *out_b.add((oc + 4) * spatial + s + 1) = f32x4_extract_lane::<0>(act45_1);
                *out_b.add((oc + 5) * spatial + s) = f32x4_extract_lane::<1>(act45_0);
                *out_b.add((oc + 5) * spatial + s + 1) = f32x4_extract_lane::<1>(act45_1);
                s += 2;
            }

            // Odd spatial tail.
            if s < spatial {
                for rr in 0..6 {
                    let wrow = weight.add((oc + rr) * in_c);
                    let xrow = packed_b.add(s * kp);
                    let mut acc = f32x4_splat(0.0);
                    let mut k = 0usize;
                    while k < k4 {
                        acc = madd_f32x4(
                            v128_load(wrow.add(k) as *const v128),
                            v128_load(xrow.add(k) as *const v128),
                            acc,
                        );
                        k += 4;
                    }
                    let mut r = hsum_f32x4(acc);
                    while k < in_c {
                        r += *wrow.add(k) * *xrow.add(k);
                        k += 1;
                    }
                    if has_bias != 0 {
                        r += *bias.add(oc + rr);
                    }
                    *out_b.add((oc + rr) * spatial + s) = apply_act(r, act);
                }
            }
            oc += 6;
        }

        // Output-channel tail (<6), still using the packed reduction-dimensional layout.
        while oc < out_c {
            let wrow = weight.add(oc * in_c);
            let bval = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
            for s in 0..spatial {
                let xrow = packed_b.add(s * kp);
                let mut acc = f32x4_splat(0.0);
                let mut k = 0usize;
                while k < k4 {
                    acc = madd_f32x4(
                        v128_load(wrow.add(k) as *const v128),
                        v128_load(xrow.add(k) as *const v128),
                        acc,
                    );
                    k += 4;
                }
                let mut r = hsum_f32x4(acc) + bval;
                while k < in_c {
                    r += *wrow.add(k) * *xrow.add(k);
                    k += 1;
                }
                *out_b.add(oc * spatial + s) = apply_act(r, act);
            }
            oc += 1;
        }
    }
}

#[inline(always)]
unsafe fn apply_act_f32x4(v: v128, act: u32) -> v128 {
    if act == 1 {
        f32x4_pmax(v, f32x4_splat(0.0))
    } else if act == 2 {
        let h = f32x4_pmin(
            f32x4_pmax(
                f32x4_mul(f32x4_add(v, f32x4_splat(3.0)), f32x4_splat(1.0 / 6.0)),
                f32x4_splat(0.0),
            ),
            f32x4_splat(1.0),
        );
        f32x4_mul(v, h)
    } else if act == 3 {
        // Same Abramowitz & Stegun erf approximation as the scalar epilogue.
        // The cheaper tanh GELU approximation is not accuracy-neutral here: it
        // visibly perturbs the recognizer's final softmax confidence.
        let z = f32x4_mul(v, f32x4_splat(0.7071067811865475));
        let a = f32x4_pmax(z, f32x4_neg(z));
        let t = f32x4_div(
            f32x4_splat(1.0),
            f32x4_add(f32x4_splat(1.0), f32x4_mul(f32x4_splat(0.3275911), a)),
        );
        let mut poly = f32x4_splat(1.061405429);
        poly = f32x4_add(f32x4_mul(poly, t), f32x4_splat(-1.453152027));
        poly = f32x4_add(f32x4_mul(poly, t), f32x4_splat(1.421413741));
        poly = f32x4_add(f32x4_mul(poly, t), f32x4_splat(-0.284496736));
        poly = f32x4_add(f32x4_mul(poly, t), f32x4_splat(0.254829592));
        poly = f32x4_mul(poly, t);
        let erf_pos = f32x4_sub(
            f32x4_splat(1.0),
            f32x4_mul(poly, exp_f32x4(f32x4_neg(f32x4_mul(a, a)))),
        );
        let sign_mask = f32x4_lt(z, f32x4_splat(0.0));
        let erf = v128_bitselect(f32x4_neg(erf_pos), erf_pos, sign_mask);
        f32x4_mul(
            f32x4_mul(f32x4_splat(0.5), v),
            f32x4_add(f32x4_splat(1.0), erf),
        )
    } else if act == 4 {
        let e = exp_f32x4(f32x4_neg(v));
        f32x4_div(f32x4_splat(1.0), f32x4_add(f32x4_splat(1.0), e))
    } else {
        v
    }
}

#[inline(always)]
unsafe fn load_strided8_f32(ptr: *const f32, stride: usize) -> (v128, v128) {
    if stride == 1 {
        (
            v128_load(ptr as *const v128),
            v128_load(ptr.add(4) as *const v128),
        )
    } else {
        let a0 = v128_load(ptr as *const v128);
        let a1 = v128_load(ptr.add(4) as *const v128);
        let b0 = v128_load(ptr.add(8) as *const v128);
        let b1 = v128_load(ptr.add(12) as *const v128);
        (
            i32x4_shuffle::<0, 2, 4, 6>(a0, a1),
            i32x4_shuffle::<0, 2, 4, 6>(b0, b1),
        )
    }
}

/// Dense non-grouped Conv2D fast path: a four-output-channel by eight-column
/// output-stationary register tile. Interior tiles never touch output memory in
/// the reduction loop; edge tiles use a scalar/shared-input path.
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_dense_fast_nchw_f32(
    inp: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: usize,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    out_c: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    has_bias: u32,
    act: u32,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let oc4 = out_c & !3;

    for b in 0..batch {
        let inp_b = inp.add(b * in_c * in_hw);
        let out_b = out.add(b * out_c * out_hw);
        let mut oc = 0usize;

        while oc < oc4 {
            let w0 = weight.add(oc * in_c * kh * kw);
            let w1 = w0.add(in_c * kh * kw);
            let w2 = w1.add(in_c * kh * kw);
            let w3 = w2.add(in_c * kh * kw);
            let o0 = out_b.add(oc * out_hw);
            let o1 = o0.add(out_hw);
            let o2 = o1.add(out_hw);
            let o3 = o2.add(out_hw);
            let b0 = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
            let b1 = if has_bias != 0 {
                *bias.add(oc + 1)
            } else {
                0.0
            };
            let b2 = if has_bias != 0 {
                *bias.add(oc + 2)
            } else {
                0.0
            };
            let b3 = if has_bias != 0 {
                *bias.add(oc + 3)
            } else {
                0.0
            };

            for oy in 0..out_h {
                let mut ox = 0usize;
                while ox < out_w {
                    let lanes = if ox + 8 <= out_w { 8 } else { out_w - ox };
                    let x_min = (ox * sw) as isize - pw as isize;
                    let x_max_used = ((ox + lanes - 1) * sw + (kw - 1)) as isize - pw as isize;
                    let x_max_load = if sw == 2 { x_max_used + 1 } else { x_max_used };
                    let interior8 = lanes == 8 && x_min >= 0 && x_max_load < in_w as isize;

                    if interior8 {
                        let mut c00 = f32x4_splat(b0);
                        let mut c01 = c00;
                        let mut c10 = f32x4_splat(b1);
                        let mut c11 = c10;
                        let mut c20 = f32x4_splat(b2);
                        let mut c21 = c20;
                        let mut c30 = f32x4_splat(b3);
                        let mut c31 = c30;

                        for ic in 0..in_c {
                            let inp_c = inp_b.add(ic * in_hw);
                            let w0_ic = w0.add(ic * kh * kw);
                            let w1_ic = w1.add(ic * kh * kw);
                            let w2_ic = w2.add(ic * kh * kw);
                            let w3_ic = w3.add(ic * kh * kw);
                            for ky in 0..kh {
                                let iy_s = (oy * sh + ky) as isize - ph as isize;
                                if iy_s < 0 || iy_s >= in_h as isize {
                                    continue;
                                }
                                let inp_row = inp_c.add((iy_s as usize) * in_w);
                                for kx in 0..kw {
                                    let ix = (ox * sw + kx) as isize - pw as isize;
                                    let (xv0, xv1) = if sw == 1 {
                                        load_strided8_f32(inp_row.add(ix as usize), 1)
                                    } else if sw == 2 {
                                        load_strided8_f32(inp_row.add(ix as usize), 2)
                                    } else {
                                        // Dense model convolutions use stride 1/2. Other strides are
                                        // handled by the scalar edge path below.
                                        (f32x4_splat(0.0), f32x4_splat(0.0))
                                    };
                                    if sw <= 2 {
                                        let wv = f32x4_splat(*w0_ic.add(ky * kw + kx));
                                        c00 = madd_f32x4(xv0, wv, c00);
                                        c01 = madd_f32x4(xv1, wv, c01);
                                        let wv1 = f32x4_splat(*w1_ic.add(ky * kw + kx));
                                        c10 = madd_f32x4(xv0, wv1, c10);
                                        c11 = madd_f32x4(xv1, wv1, c11);
                                        let wv2 = f32x4_splat(*w2_ic.add(ky * kw + kx));
                                        c20 = madd_f32x4(xv0, wv2, c20);
                                        c21 = madd_f32x4(xv1, wv2, c21);
                                        let wv3 = f32x4_splat(*w3_ic.add(ky * kw + kx));
                                        c30 = madd_f32x4(xv0, wv3, c30);
                                        c31 = madd_f32x4(xv1, wv3, c31);
                                    }
                                }
                            }
                        }

                        if sw <= 2 {
                            let orow0 = o0.add(oy * out_w + ox);
                            let orow1 = o1.add(oy * out_w + ox);
                            let orow2 = o2.add(oy * out_w + ox);
                            let orow3 = o3.add(oy * out_w + ox);
                            v128_store(orow0 as *mut v128, apply_act_f32x4(c00, act));
                            v128_store(orow0.add(4) as *mut v128, apply_act_f32x4(c01, act));
                            v128_store(orow1 as *mut v128, apply_act_f32x4(c10, act));
                            v128_store(orow1.add(4) as *mut v128, apply_act_f32x4(c11, act));
                            v128_store(orow2 as *mut v128, apply_act_f32x4(c20, act));
                            v128_store(orow2.add(4) as *mut v128, apply_act_f32x4(c21, act));
                            v128_store(orow3 as *mut v128, apply_act_f32x4(c30, act));
                            v128_store(orow3.add(4) as *mut v128, apply_act_f32x4(c31, act));
                            ox += 8;
                            continue;
                        }
                    }

                    // Edge/tail or uncommon-stride path. Input values are still shared
                    // across the four output channels, but lanes are independent scalar
                    // accumulators so padding is exact.
                    for lane in 0..lanes {
                        let xout = ox + lane;
                        let mut r0 = b0;
                        let mut r1 = b1;
                        let mut r2 = b2;
                        let mut r3 = b3;
                        for ic in 0..in_c {
                            let inp_c = inp_b.add(ic * in_hw);
                            let w0_ic = w0.add(ic * kh * kw);
                            let w1_ic = w1.add(ic * kh * kw);
                            let w2_ic = w2.add(ic * kh * kw);
                            let w3_ic = w3.add(ic * kh * kw);
                            for ky in 0..kh {
                                let iy_s = (oy * sh + ky) as isize - ph as isize;
                                if iy_s < 0 || iy_s >= in_h as isize {
                                    continue;
                                }
                                let inp_row = inp_c.add((iy_s as usize) * in_w);
                                for kx in 0..kw {
                                    let ix_s = (xout * sw + kx) as isize - pw as isize;
                                    if ix_s < 0 || ix_s >= in_w as isize {
                                        continue;
                                    }
                                    let xv = *inp_row.add(ix_s as usize);
                                    let off = ky * kw + kx;
                                    r0 += xv * *w0_ic.add(off);
                                    r1 += xv * *w1_ic.add(off);
                                    r2 += xv * *w2_ic.add(off);
                                    r3 += xv * *w3_ic.add(off);
                                }
                            }
                        }
                        *o0.add(oy * out_w + xout) = apply_act(r0, act);
                        *o1.add(oy * out_w + xout) = apply_act(r1, act);
                        *o2.add(oy * out_w + xout) = apply_act(r2, act);
                        *o3.add(oy * out_w + xout) = apply_act(r3, act);
                    }
                    ox += lanes;
                }
            }
            oc += 4;
        }

        // Output-channel tail (<4). Correctness matters here; these channels are
        // rare in the PP-OCR graphs.
        while oc < out_c {
            let w_oc = weight.add(oc * in_c * kh * kw);
            let bval = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let mut acc = bval;
                    for ic in 0..in_c {
                        let inp_c = inp_b.add(ic * in_hw);
                        let w_ic = w_oc.add(ic * kh * kw);
                        for ky in 0..kh {
                            let iy_s = (oy * sh + ky) as isize - ph as isize;
                            if iy_s < 0 || iy_s >= in_h as isize {
                                continue;
                            }
                            let inp_row = inp_c.add((iy_s as usize) * in_w);
                            for kx in 0..kw {
                                let ix_s = (ox * sw + kx) as isize - pw as isize;
                                if ix_s >= 0 && ix_s < in_w as isize {
                                    acc += *inp_row.add(ix_s as usize) * *w_ic.add(ky * kw + kx);
                                }
                            }
                        }
                    }
                    *out_b.add(oc * out_hw + oy * out_w + ox) = apply_act(acc, act);
                }
            }
            oc += 1;
        }
    }
}

/// Dense Conv2D using spatial-major input packing and tap-major
/// weight packing. Lanes vectorize input channels (rather than output columns),
/// so the reduction uses contiguous vector operands without broadcast splats.
/// `input_scratch`: batch * in_h * in_w * ceil(in_c/4)*4 floats.
/// `weight_scratch`: out_c * kh * kw * ceil(in_c/4)*4 floats.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn conv2d_packed_nchw_f32(
    inp: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: usize,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    out_c: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    has_bias: u32,
    act: u32,
    input_scratch: *mut f32,
    weight_scratch: *mut f32,
) {
    let kp = (in_c + 3) & !3;
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;

    // Pack input [C][H][W] -> [H][W][Cp].
    pack_input_spatial_major_f32(inp, input_scratch, batch, in_c, in_hw, kp);

    // Pack weights [outC][inC][kh][kw] -> [outC][kh][kw][Cp].
    for oc in 0..out_c {
        for ky in 0..kh {
            for kx in 0..kw {
                let dst = weight_scratch.add(((oc * kh + ky) * kw + kx) * kp);
                let mut ic = 0usize;
                while ic < in_c {
                    *dst.add(ic) = *weight.add(((oc * in_c + ic) * kh + ky) * kw + kx);
                    ic += 1;
                }
                while ic < kp {
                    *dst.add(ic) = 0.0;
                    ic += 1;
                }
            }
        }
    }

    let oc4 = out_c & !3;
    for b in 0..batch {
        let packed_b = input_scratch.add(b * in_hw * kp);
        let out_b = out.add(b * out_c * out_hw);
        let mut oc = 0usize;
        while oc < oc4 {
            let wp0 = weight_scratch.add(oc * kh * kw * kp);
            let wp1 = wp0.add(kh * kw * kp);
            let wp2 = wp1.add(kh * kw * kp);
            let wp3 = wp2.add(kh * kw * kp);
            let b0 = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
            let b1 = if has_bias != 0 {
                *bias.add(oc + 1)
            } else {
                0.0
            };
            let b2 = if has_bias != 0 {
                *bias.add(oc + 2)
            } else {
                0.0
            };
            let b3 = if has_bias != 0 {
                *bias.add(oc + 3)
            } else {
                0.0
            };

            for oy in 0..out_h {
                let mut ox = 0usize;
                while ox < out_w {
                    let lanes = if ox + 2 <= out_w { 2 } else { 1 };
                    let mut c00 = f32x4_splat(0.0);
                    let mut c01 = c00;
                    let mut c10 = c00;
                    let mut c11 = c00;
                    let mut c20 = c00;
                    let mut c21 = c00;
                    let mut c30 = c00;
                    let mut c31 = c00;

                    for ky in 0..kh {
                        let iy_s = (oy * sh + ky) as isize - ph as isize;
                        if iy_s < 0 || iy_s >= in_h as isize {
                            continue;
                        }
                        let iy = iy_s as usize;
                        for kx in 0..kw {
                            let ix0_s = (ox * sw + kx) as isize - pw as isize;
                            let ix1_s = ((ox + 1) * sw + kx) as isize - pw as isize;
                            let valid0 = ix0_s >= 0 && ix0_s < in_w as isize;
                            let valid1 = lanes == 2 && ix1_s >= 0 && ix1_s < in_w as isize;
                            if !valid0 && !valid1 {
                                continue;
                            }
                            let wt0 = wp0.add((ky * kw + kx) * kp);
                            let wt1 = wp1.add((ky * kw + kx) * kp);
                            let wt2 = wp2.add((ky * kw + kx) * kp);
                            let wt3 = wp3.add((ky * kw + kx) * kp);
                            let xrow0 = if valid0 {
                                packed_b.add((iy * in_w + ix0_s as usize) * kp)
                            } else {
                                packed_b
                            };
                            let xrow1 = if valid1 {
                                packed_b.add((iy * in_w + ix1_s as usize) * kp)
                            } else {
                                packed_b
                            };
                            let mut k = 0usize;
                            while k < kp {
                                let xv0 = if valid0 {
                                    v128_load(xrow0.add(k) as *const v128)
                                } else {
                                    f32x4_splat(0.0)
                                };
                                let xv1 = if valid1 {
                                    v128_load(xrow1.add(k) as *const v128)
                                } else {
                                    f32x4_splat(0.0)
                                };
                                let wv = v128_load(wt0.add(k) as *const v128);
                                c00 = madd_f32x4(wv, xv0, c00);
                                c01 = madd_f32x4(wv, xv1, c01);
                                let wv1 = v128_load(wt1.add(k) as *const v128);
                                c10 = madd_f32x4(wv1, xv0, c10);
                                c11 = madd_f32x4(wv1, xv1, c11);
                                let wv2 = v128_load(wt2.add(k) as *const v128);
                                c20 = madd_f32x4(wv2, xv0, c20);
                                c21 = madd_f32x4(wv2, xv1, c21);
                                let wv3 = v128_load(wt3.add(k) as *const v128);
                                c30 = madd_f32x4(wv3, xv0, c30);
                                c31 = madd_f32x4(wv3, xv1, c31);
                                k += 4;
                            }
                        }
                    }

                    let mut r00 = hsum_f32x4(c00) + b0;
                    let mut r10 = hsum_f32x4(c10) + b1;
                    let mut r20 = hsum_f32x4(c20) + b2;
                    let mut r30 = hsum_f32x4(c30) + b3;
                    *out_b.add(oc * out_hw + oy * out_w + ox) = apply_act(r00, act);
                    *out_b.add((oc + 1) * out_hw + oy * out_w + ox) = apply_act(r10, act);
                    *out_b.add((oc + 2) * out_hw + oy * out_w + ox) = apply_act(r20, act);
                    *out_b.add((oc + 3) * out_hw + oy * out_w + ox) = apply_act(r30, act);
                    if lanes == 2 {
                        r00 = hsum_f32x4(c01) + b0;
                        r10 = hsum_f32x4(c11) + b1;
                        r20 = hsum_f32x4(c21) + b2;
                        r30 = hsum_f32x4(c31) + b3;
                        *out_b.add(oc * out_hw + oy * out_w + ox + 1) = apply_act(r00, act);
                        *out_b.add((oc + 1) * out_hw + oy * out_w + ox + 1) = apply_act(r10, act);
                        *out_b.add((oc + 2) * out_hw + oy * out_w + ox + 1) = apply_act(r20, act);
                        *out_b.add((oc + 3) * out_hw + oy * out_w + ox + 1) = apply_act(r30, act);
                    }
                    ox += lanes;
                }
            }
            oc += 4;
        }

        // Output-channel tail (<4), reduction-vectorized one channel at a time.
        while oc < out_c {
            let wp = weight_scratch.add(oc * kh * kw * kp);
            let bval = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let mut accv = f32x4_splat(0.0);
                    for ky in 0..kh {
                        let iy_s = (oy * sh + ky) as isize - ph as isize;
                        if iy_s < 0 || iy_s >= in_h as isize {
                            continue;
                        }
                        let iy = iy_s as usize;
                        for kx in 0..kw {
                            let ix_s = (ox * sw + kx) as isize - pw as isize;
                            if ix_s < 0 || ix_s >= in_w as isize {
                                continue;
                            }
                            let xrow = packed_b.add((iy * in_w + ix_s as usize) * kp);
                            let wt = wp.add((ky * kw + kx) * kp);
                            let mut k = 0usize;
                            while k < kp {
                                accv = madd_f32x4(
                                    v128_load(wt.add(k) as *const v128),
                                    v128_load(xrow.add(k) as *const v128),
                                    accv,
                                );
                                k += 4;
                            }
                        }
                    }
                    *out_b.add(oc * out_hw + oy * out_w + ox) =
                        apply_act(hsum_f32x4(accv) + bval, act);
                }
            }
            oc += 1;
        }
    }
}

/// Depthwise Conv2D vectorized across output width. Each lane is an output
/// column, so input taps are contiguous for stride 1 and gathered for stride 2.
#[allow(clippy::too_many_arguments)]
unsafe fn depthwise_conv2d_fast_nchw_f32(
    inp: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: usize,
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    has_bias: u32,
    act: u32,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    for bc in 0..batch * channels {
        let inp_c = inp.add(bc * in_hw);
        let out_c = out.add(bc * out_hw);
        let w_c = weight.add((bc % channels) * kh * kw);
        let bval = if has_bias != 0 {
            *bias.add(bc % channels)
        } else {
            0.0
        };
        for oy in 0..out_h {
            let mut ox = 0usize;
            while ox < out_w {
                let lanes = if ox + 8 <= out_w { 8 } else { out_w - ox };
                let x_min = (ox * sw) as isize - pw as isize;
                let x_max_used = ((ox + lanes - 1) * sw + kw - 1) as isize - pw as isize;
                let x_max_load = if sw == 2 { x_max_used + 1 } else { x_max_used };
                let interior = lanes == 8 && x_min >= 0 && x_max_load < in_w as isize && sw <= 2;
                if interior {
                    let mut acc0 = f32x4_splat(bval);
                    let mut acc1 = acc0;
                    for ky in 0..kh {
                        let iy_s = (oy * sh + ky) as isize - ph as isize;
                        if iy_s < 0 || iy_s >= in_h as isize {
                            continue;
                        }
                        let iy = iy_s as usize;
                        let row = inp_c.add(iy * in_w);
                        for kx in 0..kw {
                            let ix = ox * sw + kx - pw;
                            let (xv0, xv1) = if sw == 1 {
                                (
                                    v128_load(row.add(ix) as *const v128),
                                    v128_load(row.add(ix + 4) as *const v128),
                                )
                            } else {
                                load_strided8_f32(row.add(ix), 2)
                            };
                            let wv = f32x4_splat(*w_c.add(ky * kw + kx));
                            acc0 = madd_f32x4(xv0, wv, acc0);
                            acc1 = madd_f32x4(xv1, wv, acc1);
                        }
                    }
                    let orow = out_c.add(oy * out_w + ox);
                    v128_store(orow as *mut v128, apply_act_f32x4(acc0, act));
                    v128_store(orow.add(4) as *mut v128, apply_act_f32x4(acc1, act));
                    ox += 8;
                    continue;
                }

                for lane in 0..lanes {
                    let xout = ox + lane;
                    let mut acc = bval;
                    for ky in 0..kh {
                        let iy_s = (oy * sh + ky) as isize - ph as isize;
                        if iy_s < 0 || iy_s >= in_h as isize {
                            continue;
                        }
                        let row = inp_c.add((iy_s as usize) * in_w);
                        for kx in 0..kw {
                            let ix_s = (xout * sw + kx) as isize - pw as isize;
                            if ix_s >= 0 && ix_s < in_w as isize {
                                acc += *row.add(ix_s as usize) * *w_c.add(ky * kw + kx);
                            }
                        }
                    }
                    *out_c.add(oy * out_w + xout) = apply_act(acc, act);
                }
                ox += lanes;
            }
        }
    }
}

/// General batched Conv2D NCHW (supports groups, stride, pad, dilation, fused activation).
#[no_mangle]
pub unsafe extern "C" fn conv2d_nchw_f32(
    inp: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    batch: usize,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    out_c: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    groups: usize,
    has_bias: u32,
    act: u32,
) {
    if groups == in_c && out_c == in_c && dh == 1 && dw == 1 {
        depthwise_conv2d_fast_nchw_f32(
            inp, weight, bias, out, batch, in_c, in_h, in_w, out_h, out_w, kh, kw, sh, sw, ph, pw,
            has_bias, act,
        );
        return;
    }
    if groups == 1 && dh == 1 && dw == 1 {
        conv2d_dense_fast_nchw_f32(
            inp, weight, bias, out, batch, in_c, in_h, in_w, out_c, out_h, out_w, kh, kw, sh, sw,
            ph, pw, has_bias, act,
        );
        return;
    }
    let ic_per_g = in_c / groups;
    let oc_per_g = out_c / groups;
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;

    for b in 0..batch {
        let inp_b = inp.add(b * in_c * in_hw);
        let out_b = out.add(b * out_c * out_hw);

        for oc in 0..out_c {
            let g = oc / oc_per_g;
            let ic_base = g * ic_per_g;
            let bval = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
            let w_oc = weight.add(oc * ic_per_g * kh * kw);
            let out_oc = out_b.add(oc * out_hw);

            for oy in 0..out_h {
                let out_row = out_oc.add(oy * out_w);
                // Initialize row with bias
                for ox in 0..out_w {
                    *out_row.add(ox) = bval;
                }

                for ic_l in 0..ic_per_g {
                    let inp_c = inp_b.add((ic_base + ic_l) * in_hw);
                    let w_ic = w_oc.add(ic_l * kh * kw);
                    for ky in 0..kh {
                        let iy_s = (oy * sh + ky * dh) as isize - ph as isize;
                        if iy_s < 0 || iy_s >= in_h as isize {
                            continue;
                        }
                        let inp_row = inp_c.add((iy_s as usize) * in_w);
                        for kx in 0..kw {
                            let wval = *w_ic.add(ky * kw + kx);
                            if wval == 0.0 {
                                continue;
                            }
                            let k_off = (kx * dw) as isize - pw as isize;
                            if sw == 1 {
                                let ox_start = if k_off < 0 { (-k_off) as usize } else { 0 };
                                let ox_end_raw = (in_w as isize) - k_off;
                                if ox_end_raw <= ox_start as isize {
                                    continue;
                                }
                                let ox_end = if (ox_end_raw as usize) < out_w {
                                    ox_end_raw as usize
                                } else {
                                    out_w
                                };
                                let wv = f32x4_splat(wval);
                                let mut ox = ox_start;
                                while ox + 4 <= ox_end {
                                    let ix = (ox as isize + k_off) as usize;
                                    let xv = v128_load(inp_row.add(ix) as *const v128);
                                    let ov = v128_load(out_row.add(ox) as *const v128);
                                    v128_store(
                                        out_row.add(ox) as *mut v128,
                                        madd_f32x4(xv, wv, ov),
                                    );
                                    ox += 4;
                                }
                                while ox < ox_end {
                                    let ix = (ox as isize + k_off) as usize;
                                    *out_row.add(ox) += *inp_row.add(ix) * wval;
                                    ox += 1;
                                }
                            } else if sw == 2 {
                                // SIMD128 stride-2 gather via i32x4_shuffle::<0, 2, 4, 6>
                                let ox_start = if k_off < 0 {
                                    ((-k_off + 1) / 2) as usize
                                } else {
                                    0
                                };
                                let ox_end_raw = (in_w as isize - 1 - k_off) / 2 + 1;
                                if ox_end_raw <= ox_start as isize {
                                    continue;
                                }
                                let ox_end = if (ox_end_raw as usize) < out_w {
                                    ox_end_raw as usize
                                } else {
                                    out_w
                                };
                                let wv = f32x4_splat(wval);
                                let mut ox = ox_start;
                                // Need ix + 7 < in_w => ox*2 + k_off + 7 < in_w
                                while ox + 4 <= ox_end {
                                    let ix = ((ox * 2) as isize + k_off) as usize;
                                    if ix + 8 <= in_w {
                                        let v0 = v128_load(inp_row.add(ix) as *const v128);
                                        let v1 = v128_load(inp_row.add(ix + 4) as *const v128);
                                        let xv = i32x4_shuffle::<0, 2, 4, 6>(v0, v1);
                                        let ov = v128_load(out_row.add(ox) as *const v128);
                                        v128_store(
                                            out_row.add(ox) as *mut v128,
                                            madd_f32x4(xv, wv, ov),
                                        );
                                        ox += 4;
                                    } else {
                                        break;
                                    }
                                }
                                while ox < ox_end {
                                    let ix = ((ox * 2) as isize + k_off) as usize;
                                    *out_row.add(ox) += *inp_row.add(ix) * wval;
                                    ox += 1;
                                }
                            } else {
                                for ox in 0..out_w {
                                    let ix_s = (ox * sw) as isize + k_off;
                                    if ix_s >= 0 && ix_s < in_w as isize {
                                        *out_row.add(ox) += *inp_row.add(ix_s as usize) * wval;
                                    }
                                }
                            }
                        }
                    }
                }

                if act == 1 {
                    let zero = f32x4_splat(0.0);
                    let mut ox = 0usize;
                    while ox + 4 <= out_w {
                        let v = v128_load(out_row.add(ox) as *const v128);
                        v128_store(out_row.add(ox) as *mut v128, f32x4_pmax(v, zero));
                        ox += 4;
                    }
                    while ox < out_w {
                        let p = out_row.add(ox);
                        if *p < 0.0 {
                            *p = 0.0;
                        }
                        ox += 1;
                    }
                } else if act != 0 {
                    for ox in 0..out_w {
                        let p = out_row.add(ox);
                        *p = apply_act(*p, act);
                    }
                }
            }
        }
    }
}

/// Batched MatMul [batch, M, K] x [batch_or_1, K, N] -> [batch, M, N] with SIMD128.
/// The main tile keeps four output rows in registers so each streamed pair of
/// B vectors feeds eight FMAs before being evicted. Unlike the convolution
/// kernels, lanes run across contiguous output columns, so no transposing
/// epilogue is needed.
#[no_mangle]
pub unsafe extern "C" fn matmul_f32(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    batch: usize,
    b_has_batch: u32,
    m: usize,
    k: usize,
    n: usize,
) {
    for ba in 0..batch {
        let a_b = a.add(ba * m * k);
        let b_b = if b_has_batch != 0 {
            b.add(ba * k * n)
        } else {
            b
        };
        let o_b = out.add(ba * m * n);

        let mut r = 0usize;
        while r + 4 <= m {
            let a0 = a_b.add(r * k);
            let a1 = a0.add(k);
            let a2 = a1.add(k);
            let a3 = a2.add(k);
            let o0 = o_b.add(r * n);
            let o1 = o0.add(n);
            let o2 = o1.add(n);
            let o3 = o2.add(n);

            let mut c = 0usize;
            while c + 8 <= n {
                let mut c00 = f32x4_splat(0.0);
                let mut c01 = c00;
                let mut c10 = c00;
                let mut c11 = c00;
                let mut c20 = c00;
                let mut c21 = c00;
                let mut c30 = c00;
                let mut c31 = c00;
                for kk in 0..k {
                    let b0 = v128_load(b_b.add(kk * n + c) as *const v128);
                    let b1 = v128_load(b_b.add(kk * n + c + 4) as *const v128);
                    let av = f32x4_splat(*a0.add(kk));
                    c00 = madd_f32x4(av, b0, c00);
                    c01 = madd_f32x4(av, b1, c01);
                    let av1 = f32x4_splat(*a1.add(kk));
                    c10 = madd_f32x4(av1, b0, c10);
                    c11 = madd_f32x4(av1, b1, c11);
                    let av2 = f32x4_splat(*a2.add(kk));
                    c20 = madd_f32x4(av2, b0, c20);
                    c21 = madd_f32x4(av2, b1, c21);
                    let av3 = f32x4_splat(*a3.add(kk));
                    c30 = madd_f32x4(av3, b0, c30);
                    c31 = madd_f32x4(av3, b1, c31);
                }
                v128_store(o0.add(c) as *mut v128, c00);
                v128_store(o0.add(c + 4) as *mut v128, c01);
                v128_store(o1.add(c) as *mut v128, c10);
                v128_store(o1.add(c + 4) as *mut v128, c11);
                v128_store(o2.add(c) as *mut v128, c20);
                v128_store(o2.add(c + 4) as *mut v128, c21);
                v128_store(o3.add(c) as *mut v128, c30);
                v128_store(o3.add(c + 4) as *mut v128, c31);
                c += 8;
            }
            while c + 4 <= n {
                let mut c0v = f32x4_splat(0.0);
                let mut c1v = c0v;
                let mut c2v = c0v;
                let mut c3v = c0v;
                for kk in 0..k {
                    let bv = v128_load(b_b.add(kk * n + c) as *const v128);
                    c0v = madd_f32x4(f32x4_splat(*a0.add(kk)), bv, c0v);
                    c1v = madd_f32x4(f32x4_splat(*a1.add(kk)), bv, c1v);
                    c2v = madd_f32x4(f32x4_splat(*a2.add(kk)), bv, c2v);
                    c3v = madd_f32x4(f32x4_splat(*a3.add(kk)), bv, c3v);
                }
                v128_store(o0.add(c) as *mut v128, c0v);
                v128_store(o1.add(c) as *mut v128, c1v);
                v128_store(o2.add(c) as *mut v128, c2v);
                v128_store(o3.add(c) as *mut v128, c3v);
                c += 4;
            }
            while c < n {
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                for kk in 0..k {
                    let bv = *b_b.add(kk * n + c);
                    s0 += *a0.add(kk) * bv;
                    s1 += *a1.add(kk) * bv;
                    s2 += *a2.add(kk) * bv;
                    s3 += *a3.add(kk) * bv;
                }
                *o0.add(c) = s0;
                *o1.add(c) = s1;
                *o2.add(c) = s2;
                *o3.add(c) = s3;
                c += 1;
            }
            r += 4;
        }

        // Remaining rows use output-column vectors with a K-outer loop.
        while r < m {
            let a_row = a_b.add(r * k);
            let o_row = o_b.add(r * n);
            let mut c = 0usize;
            while c + 4 <= n {
                let mut acc = f32x4_splat(0.0);
                for kk in 0..k {
                    let av = f32x4_splat(*a_row.add(kk));
                    let bv = v128_load(b_b.add(kk * n + c) as *const v128);
                    acc = madd_f32x4(av, bv, acc);
                }
                v128_store(o_row.add(c) as *mut v128, acc);
                c += 4;
            }
            while c < n {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum += *a_row.add(kk) * *b_b.add(kk * n + c);
                }
                *o_row.add(c) = sum;
                c += 1;
            }
            r += 1;
        }
    }
}

/// Pack a row-major [K, N] matrix into column panels of four lanes:
/// [ceil(N/4)][K][4]. Padding lanes are zero-filled. Static model weights use
/// this layout so the fused CTC GEMM streams its large matrix contiguously.
#[no_mangle]
pub unsafe extern "C" fn pack_b4_f32(src: *const f32, dst: *mut f32, k: usize, n: usize) {
    let blocks = (n + 3) / 4;
    for nb in 0..blocks {
        let n0 = nb * 4;
        for kk in 0..k {
            let srow = src.add(kk * n + n0);
            let drow = dst.add((nb * k + kk) * 4);
            if n0 + 4 <= n {
                v128_store(drow as *mut v128, v128_load(srow as *const v128));
            } else {
                for lane in 0..4 {
                    let nn = n0 + lane;
                    *drow.add(lane) = if nn < n { *srow.add(lane) } else { 0.0 };
                }
            }
        }
    }
}

/// Fused CTC ArgMax over a packed [ceil(N/4)][hidden][4] classifier weight.
/// Processes eight time rows per block so every streamed weight vector feeds
/// eight independent accumulators, then applies the argmax/softmax epilogue
/// without materializing the full [bt, num_classes] logits tensor.
/// `logits_scratch` must have room for 8 * ceil(num_classes/4)*4 floats.
#[no_mangle]
pub unsafe extern "C" fn fused_ctc_argmax_packed_f32(
    feat: *const f32,
    packed_weight: *const f32,
    bias: *const f32,
    out_ids: *mut u32,
    out_probs: *mut f32,
    logits_scratch: *mut f32,
    bt: usize,
    hidden: usize,
    num_classes: usize,
) {
    let padded_classes = (num_classes + 3) & !3;
    let class_blocks = padded_classes / 4;
    let hidden4 = hidden & !3;
    let zero = f32x4_splat(0.0);

    let mut row0 = 0usize;
    while row0 < bt {
        let rows = if row0 + 8 <= bt { 8 } else { bt - row0 };
        let scratch_block = logits_scratch;

        if rows == 8 {
            for nb in 0..class_blocks {
                let n0 = nb * 4;
                let biasv = if n0 + 4 <= num_classes {
                    v128_load(bias.add(n0) as *const v128)
                } else {
                    let mut tmp = [0.0f32; 4];
                    for lane in 0..4 {
                        let nn = n0 + lane;
                        if nn < num_classes {
                            tmp[lane] = *bias.add(nn);
                        }
                    }
                    v128_load(tmp.as_ptr() as *const v128)
                };
                let mut acc0 = biasv;
                let mut acc1 = biasv;
                let mut acc2 = biasv;
                let mut acc3 = biasv;
                let mut acc4 = biasv;
                let mut acc5 = biasv;
                let mut acc6 = biasv;
                let mut acc7 = biasv;
                let f0 = feat.add(row0 * hidden);
                let f1 = f0.add(hidden);
                let f2 = f1.add(hidden);
                let f3 = f2.add(hidden);
                let f4 = f3.add(hidden);
                let f5 = f4.add(hidden);
                let f6 = f5.add(hidden);
                let f7 = f6.add(hidden);
                let panel = packed_weight.add(nb * hidden * 4);

                let mut kk = 0usize;
                while kk < hidden4 {
                    let wv0 = v128_load(panel.add(kk * 4) as *const v128);
                    let wv1 = v128_load(panel.add((kk + 1) * 4) as *const v128);
                    let wv2 = v128_load(panel.add((kk + 2) * 4) as *const v128);
                    let wv3 = v128_load(panel.add((kk + 3) * 4) as *const v128);

                    let a0 = f32x4_splat(*f0.add(kk));
                    acc0 = madd_f32x4(a0, wv0, acc0);
                    let a1 = f32x4_splat(*f1.add(kk));
                    acc1 = madd_f32x4(a1, wv0, acc1);
                    let a2 = f32x4_splat(*f2.add(kk));
                    acc2 = madd_f32x4(a2, wv0, acc2);
                    let a3 = f32x4_splat(*f3.add(kk));
                    acc3 = madd_f32x4(a3, wv0, acc3);
                    let a4 = f32x4_splat(*f4.add(kk));
                    acc4 = madd_f32x4(a4, wv0, acc4);
                    let a5 = f32x4_splat(*f5.add(kk));
                    acc5 = madd_f32x4(a5, wv0, acc5);
                    let a6 = f32x4_splat(*f6.add(kk));
                    acc6 = madd_f32x4(a6, wv0, acc6);
                    let a7 = f32x4_splat(*f7.add(kk));
                    acc7 = madd_f32x4(a7, wv0, acc7);

                    let a0b = f32x4_splat(*f0.add(kk + 1));
                    acc0 = madd_f32x4(a0b, wv1, acc0);
                    let a1b = f32x4_splat(*f1.add(kk + 1));
                    acc1 = madd_f32x4(a1b, wv1, acc1);
                    let a2b = f32x4_splat(*f2.add(kk + 1));
                    acc2 = madd_f32x4(a2b, wv1, acc2);
                    let a3b = f32x4_splat(*f3.add(kk + 1));
                    acc3 = madd_f32x4(a3b, wv1, acc3);
                    let a4b = f32x4_splat(*f4.add(kk + 1));
                    acc4 = madd_f32x4(a4b, wv1, acc4);
                    let a5b = f32x4_splat(*f5.add(kk + 1));
                    acc5 = madd_f32x4(a5b, wv1, acc5);
                    let a6b = f32x4_splat(*f6.add(kk + 1));
                    acc6 = madd_f32x4(a6b, wv1, acc6);
                    let a7b = f32x4_splat(*f7.add(kk + 1));
                    acc7 = madd_f32x4(a7b, wv1, acc7);

                    let a0c = f32x4_splat(*f0.add(kk + 2));
                    acc0 = madd_f32x4(a0c, wv2, acc0);
                    let a1c = f32x4_splat(*f1.add(kk + 2));
                    acc1 = madd_f32x4(a1c, wv2, acc1);
                    let a2c = f32x4_splat(*f2.add(kk + 2));
                    acc2 = madd_f32x4(a2c, wv2, acc2);
                    let a3c = f32x4_splat(*f3.add(kk + 2));
                    acc3 = madd_f32x4(a3c, wv2, acc3);
                    let a4c = f32x4_splat(*f4.add(kk + 2));
                    acc4 = madd_f32x4(a4c, wv2, acc4);
                    let a5c = f32x4_splat(*f5.add(kk + 2));
                    acc5 = madd_f32x4(a5c, wv2, acc5);
                    let a6c = f32x4_splat(*f6.add(kk + 2));
                    acc6 = madd_f32x4(a6c, wv2, acc6);
                    let a7c = f32x4_splat(*f7.add(kk + 2));
                    acc7 = madd_f32x4(a7c, wv2, acc7);

                    let a0d = f32x4_splat(*f0.add(kk + 3));
                    acc0 = madd_f32x4(a0d, wv3, acc0);
                    let a1d = f32x4_splat(*f1.add(kk + 3));
                    acc1 = madd_f32x4(a1d, wv3, acc1);
                    let a2d = f32x4_splat(*f2.add(kk + 3));
                    acc2 = madd_f32x4(a2d, wv3, acc2);
                    let a3d = f32x4_splat(*f3.add(kk + 3));
                    acc3 = madd_f32x4(a3d, wv3, acc3);
                    let a4d = f32x4_splat(*f4.add(kk + 3));
                    acc4 = madd_f32x4(a4d, wv3, acc4);
                    let a5d = f32x4_splat(*f5.add(kk + 3));
                    acc5 = madd_f32x4(a5d, wv3, acc5);
                    let a6d = f32x4_splat(*f6.add(kk + 3));
                    acc6 = madd_f32x4(a6d, wv3, acc6);
                    let a7d = f32x4_splat(*f7.add(kk + 3));
                    acc7 = madd_f32x4(a7d, wv3, acc7);
                    kk += 4;
                }
                while kk < hidden {
                    let wv = v128_load(panel.add(kk * 4) as *const v128);
                    acc0 = madd_f32x4(f32x4_splat(*f0.add(kk)), wv, acc0);
                    acc1 = madd_f32x4(f32x4_splat(*f1.add(kk)), wv, acc1);
                    acc2 = madd_f32x4(f32x4_splat(*f2.add(kk)), wv, acc2);
                    acc3 = madd_f32x4(f32x4_splat(*f3.add(kk)), wv, acc3);
                    acc4 = madd_f32x4(f32x4_splat(*f4.add(kk)), wv, acc4);
                    acc5 = madd_f32x4(f32x4_splat(*f5.add(kk)), wv, acc5);
                    acc6 = madd_f32x4(f32x4_splat(*f6.add(kk)), wv, acc6);
                    acc7 = madd_f32x4(f32x4_splat(*f7.add(kk)), wv, acc7);
                    kk += 1;
                }

                v128_store(scratch_block.add(n0) as *mut v128, acc0);
                v128_store(scratch_block.add(padded_classes + n0) as *mut v128, acc1);
                v128_store(
                    scratch_block.add(2 * padded_classes + n0) as *mut v128,
                    acc2,
                );
                v128_store(
                    scratch_block.add(3 * padded_classes + n0) as *mut v128,
                    acc3,
                );
                v128_store(
                    scratch_block.add(4 * padded_classes + n0) as *mut v128,
                    acc4,
                );
                v128_store(
                    scratch_block.add(5 * padded_classes + n0) as *mut v128,
                    acc5,
                );
                v128_store(
                    scratch_block.add(6 * padded_classes + n0) as *mut v128,
                    acc6,
                );
                v128_store(
                    scratch_block.add(7 * padded_classes + n0) as *mut v128,
                    acc7,
                );
            }
        } else {
            // Short tail block: same packed layout, one row at a time.
            for rr in 0..rows {
                let f_row = feat.add((row0 + rr) * hidden);
                let scratch_row = scratch_block.add(rr * padded_classes);
                for nb in 0..class_blocks {
                    let n0 = nb * 4;
                    let mut acc = if n0 + 4 <= num_classes {
                        v128_load(bias.add(n0) as *const v128)
                    } else {
                        let mut tmp = [0.0f32; 4];
                        for lane in 0..4 {
                            let nn = n0 + lane;
                            if nn < num_classes {
                                tmp[lane] = *bias.add(nn);
                            }
                        }
                        v128_load(tmp.as_ptr() as *const v128)
                    };
                    let panel = packed_weight.add(nb * hidden * 4);
                    for kk in 0..hidden {
                        let wv = v128_load(panel.add(kk * 4) as *const v128);
                        acc = madd_f32x4(f32x4_splat(*f_row.add(kk)), wv, acc);
                    }
                    v128_store(scratch_row.add(n0) as *mut v128, acc);
                }
            }
        }

        // Epilogue: argmax plus the max-class softmax probability for each row.
        for rr in 0..rows {
            let logits = scratch_block.add(rr * padded_classes);
            let mut best_val = -3.4e38f32;
            let mut best_id = 0u32;
            for cc in 0..num_classes {
                let v = *logits.add(cc);
                if v > best_val {
                    best_val = v;
                    best_id = cc as u32;
                }
            }
            let mut sum_v = zero;
            let max_v = f32x4_splat(best_val);
            let c4 = num_classes & !3;
            let mut cc = 0usize;
            while cc < c4 {
                let lv = v128_load(logits.add(cc) as *const v128);
                sum_v = f32x4_add(sum_v, exp_f32x4(f32x4_sub(lv, max_v)));
                cc += 4;
            }
            let mut tmp = [0.0f32; 4];
            v128_store(tmp.as_mut_ptr() as *mut v128, sum_v);
            let mut sum_exp = tmp[0] + tmp[1] + tmp[2] + tmp[3];
            while cc < num_classes {
                sum_exp += exp_f32(*logits.add(cc) - best_val);
                cc += 1;
            }
            *out_ids.add(row0 + rr) = best_id;
            *out_probs.add(row0 + rr) = 1.0 / sum_exp;
        }
        row0 += rows;
    }
}

/// Fast SIMD128 exp(x) for 4 f32 lanes (max rel err < 1e-6 on [-80, 80]).
#[inline(always)]
unsafe fn exp_f32x4(x: v128) -> v128 {
    let min_x = f32x4_splat(-80.0);
    let max_x = f32x4_splat(80.0);
    let xc = f32x4_pmin(f32x4_pmax(x, min_x), max_x);
    let log2e = f32x4_splat(1.4426950408889634);
    let ln2 = f32x4_splat(0.6931471805599453);
    let half = f32x4_splat(0.5);
    let one = f32x4_splat(1.0);
    // n = floor(xc * log2e + 0.5)
    let fx = f32x4_floor(f32x4_add(f32x4_mul(xc, log2e), half));
    let r = f32x4_sub(xc, f32x4_mul(fx, ln2));
    // Horner polynomial: 1 + r*(1 + r*(0.5 + r*(1/6 + r*(1/24 + r/120))))
    let mut p = f32x4_splat(1.0 / 120.0);
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 24.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 6.0));
    p = f32x4_add(f32x4_mul(p, r), half);
    p = f32x4_add(f32x4_mul(p, r), one);
    p = f32x4_add(f32x4_mul(p, r), one);
    let ni = i32x4_add(i32x4_trunc_sat_f32x4(fx), i32x4_splat(127));
    let pow2 = i32x4_shl(ni, 23);
    f32x4_mul(p, pow2)
}

/// Global average pool over each contiguous NCHW channel plane.
#[no_mangle]
pub unsafe extern "C" fn global_avg_pool_f32(
    inp: *const f32,
    out: *mut f32,
    planes: usize,
    hw: usize,
) {
    for plane in 0..planes {
        let src = inp.add(plane * hw);
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = acc0;
        let mut i = 0usize;
        while i + 8 <= hw {
            acc0 = f32x4_add(acc0, v128_load(src.add(i) as *const v128));
            acc1 = f32x4_add(acc1, v128_load(src.add(i + 4) as *const v128));
            i += 8;
        }
        while i + 4 <= hw {
            acc0 = f32x4_add(acc0, v128_load(src.add(i) as *const v128));
            i += 4;
        }
        let mut sum = hsum_f32x4(f32x4_add(acc0, acc1));
        while i < hw {
            sum += *src.add(i);
            i += 1;
        }
        *out.add(plane) = sum / hw as f32;
    }
}

/// Generic tensor transpose for ranks up to 5. Dimensions and permutation are
/// padded with trailing ones/identity entries by the host.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn transpose_f32(
    inp: *const f32,
    out: *mut f32,
    rank: usize,
    d0: usize,
    d1: usize,
    d2: usize,
    d3: usize,
    d4: usize,
    p0: usize,
    p1: usize,
    p2: usize,
    p3: usize,
    p4: usize,
) {
    let dims = [d0, d1, d2, d3, d4];
    let perm = [p0, p1, p2, p3, p4];
    let mut in_strides = [1usize; 5];
    let mut out_dims = [1usize; 5];
    let mut out_strides = [1usize; 5];
    for i in (0..4).rev() {
        in_strides[i] = in_strides[i + 1] * dims[i + 1];
    }
    for i in 0..rank {
        out_dims[i] = dims[perm[i]];
    }
    for i in (0..4).rev() {
        out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
    }
    let mut len = 1usize;
    for i in 0..rank {
        len *= out_dims[i];
    }
    for idx in 0..len {
        let mut rem = idx;
        let mut src = 0usize;
        for d in 0..rank {
            let coord = rem / out_strides[d];
            rem -= coord * out_strides[d];
            src += coord * in_strides[perm[d]];
        }
        *out.add(idx) = *inp.add(src);
    }
}

/// LayerNorm over the last dimension in WASM-SIMD.
#[no_mangle]
pub unsafe extern "C" fn layer_norm_f32(
    inp: *const f32,
    gamma: *const f32,
    beta: *const f32,
    out: *mut f32,
    rows: usize,
    dim: usize,
    eps: f32,
) {
    for r in 0..rows {
        let base = r * dim;
        let x = inp.add(base);
        let o = out.add(base);
        let mut sumv = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= dim {
            sumv = f32x4_add(sumv, v128_load(x.add(i) as *const v128));
            i += 4;
        }
        let mut sum = hsum_f32x4(sumv);
        while i < dim {
            sum += *x.add(i);
            i += 1;
        }
        let mean = sum / dim as f32;
        let meanv = f32x4_splat(mean);
        let mut varv = f32x4_splat(0.0);
        i = 0;
        while i + 4 <= dim {
            let d = f32x4_sub(v128_load(x.add(i) as *const v128), meanv);
            varv = madd_f32x4(d, d, varv);
            i += 4;
        }
        let mut variance = hsum_f32x4(varv);
        while i < dim {
            let d = *x.add(i) - mean;
            variance += d * d;
            i += 1;
        }
        let inv_std = 1.0 / sqrt_f32(variance / dim as f32 + eps);
        let invv = f32x4_splat(inv_std);
        i = 0;
        while i + 4 <= dim {
            let xv = v128_load(x.add(i) as *const v128);
            let gv = v128_load(gamma.add(i) as *const v128);
            let bv = v128_load(beta.add(i) as *const v128);
            let normalized = madd_f32x4(f32x4_mul(f32x4_sub(xv, meanv), invv), gv, bv);
            v128_store(o.add(i) as *mut v128, normalized);
            i += 4;
        }
        while i < dim {
            *o.add(i) = (*x.add(i) - mean) * inv_std * *gamma.add(i) + *beta.add(i);
            i += 1;
        }
    }
}

/// Softmax over the last dimension in WASM-SIMD.
#[no_mangle]
pub unsafe extern "C" fn softmax_last_f32(inp: *const f32, out: *mut f32, rows: usize, dim: usize) {
    for r in 0..rows {
        let x = inp.add(r * dim);
        let o = out.add(r * dim);
        let mut maxv = f32x4_splat(-3.4e38);
        let mut i = 0usize;
        while i + 4 <= dim {
            maxv = f32x4_pmax(maxv, v128_load(x.add(i) as *const v128));
            i += 4;
        }
        let mut mx = f32x4_extract_lane::<0>(maxv);
        mx = mx.max(f32x4_extract_lane::<1>(maxv));
        mx = mx.max(f32x4_extract_lane::<2>(maxv));
        mx = mx.max(f32x4_extract_lane::<3>(maxv));
        while i < dim {
            mx = mx.max(*x.add(i));
            i += 1;
        }
        let mxv = f32x4_splat(mx);
        let mut sumv = f32x4_splat(0.0);
        i = 0;
        while i + 4 <= dim {
            let e = exp_f32x4(f32x4_sub(v128_load(x.add(i) as *const v128), mxv));
            v128_store(o.add(i) as *mut v128, e);
            sumv = f32x4_add(sumv, e);
            i += 4;
        }
        let mut sum = hsum_f32x4(sumv);
        while i < dim {
            let e = exp_f32(*x.add(i) - mx);
            *o.add(i) = e;
            sum += e;
            i += 1;
        }
        let inv = f32x4_splat(1.0 / sum);
        i = 0;
        while i + 4 <= dim {
            let e = v128_load(o.add(i) as *const v128);
            v128_store(o.add(i) as *mut v128, f32x4_mul(e, inv));
            i += 4;
        }
        let invs = 1.0 / sum;
        while i < dim {
            *o.add(i) *= invs;
            i += 1;
        }
    }
}

/// Elementwise unary op in WASM-SIMD:
/// kind: 0=relu, 1=sigmoid, 2=hardswish, 3=hardsigmoid, 4=gelu, 5=erf
#[no_mangle]
pub unsafe extern "C" fn unary_f32(
    inp: *const f32,
    out: *mut f32,
    len: usize,
    kind: u32,
    alpha: f32,
    beta: f32,
) {
    let mut i = 0usize;
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    if kind == 0 {
        while i + 4 <= len {
            let v = v128_load(inp.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, f32x4_pmax(v, zero));
            i += 4;
        }
        while i < len {
            let x = *inp.add(i);
            *out.add(i) = if x > 0.0 { x } else { 0.0 };
            i += 1;
        }
    } else if kind == 3 {
        let av = f32x4_splat(alpha);
        let bv = f32x4_splat(beta);
        while i + 4 <= len {
            let v = v128_load(inp.add(i) as *const v128);
            let h = f32x4_pmin(f32x4_pmax(f32x4_add(f32x4_mul(v, av), bv), zero), one);
            v128_store(out.add(i) as *mut v128, h);
            i += 4;
        }
        while i < len {
            let mut h = *inp.add(i) * alpha + beta;
            if h < 0.0 {
                h = 0.0;
            } else if h > 1.0 {
                h = 1.0;
            }
            *out.add(i) = h;
            i += 1;
        }
    } else if kind == 2 {
        let av = f32x4_splat(alpha);
        let bv = f32x4_splat(beta);
        while i + 4 <= len {
            let v = v128_load(inp.add(i) as *const v128);
            let h = f32x4_pmin(f32x4_pmax(f32x4_add(f32x4_mul(v, av), bv), zero), one);
            v128_store(out.add(i) as *mut v128, f32x4_mul(v, h));
            i += 4;
        }
        while i < len {
            let x = *inp.add(i);
            let mut h = x * alpha + beta;
            if h < 0.0 {
                h = 0.0;
            } else if h > 1.0 {
                h = 1.0;
            }
            *out.add(i) = x * h;
            i += 1;
        }
    } else if kind == 1 {
        while i + 4 <= len {
            let v = v128_load(inp.add(i) as *const v128);
            let e = exp_f32x4(f32x4_neg(v));
            v128_store(out.add(i) as *mut v128, f32x4_div(one, f32x4_add(one, e)));
            i += 4;
        }
        while i < len {
            let x = *inp.add(i);
            *out.add(i) = 1.0 / (1.0 + exp_f32(-x));
            i += 1;
        }
    } else if kind == 4 {
        while i + 4 <= len {
            let x = v128_load(inp.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, apply_act_f32x4(x, 3));
            i += 4;
        }
        while i < len {
            *out.add(i) = apply_act(*inp.add(i), 3);
            i += 1;
        }
    } else {
        // SIMD128 Abramowitz & Stegun erf approximation
        let p_c = f32x4_splat(0.3275911);
        let a1 = f32x4_splat(0.254829592);
        let a2 = f32x4_splat(-0.284496736);
        let a3 = f32x4_splat(1.421413741);
        let a4 = f32x4_splat(-1.453152027);
        let a5 = f32x4_splat(1.061405429);
        let sign_mask = i32x4_splat(-0x7fff_ffff - 1);
        while i + 4 <= len {
            let x = v128_load(inp.add(i) as *const v128);
            let ax = f32x4_abs(x);
            let t = f32x4_div(one, f32x4_add(one, f32x4_mul(p_c, ax)));
            let mut poly = f32x4_add(f32x4_mul(a5, t), a4);
            poly = f32x4_add(f32x4_mul(poly, t), a3);
            poly = f32x4_add(f32x4_mul(poly, t), a2);
            poly = f32x4_add(f32x4_mul(poly, t), a1);
            let e = exp_f32x4(f32x4_neg(f32x4_mul(ax, ax)));
            let y = f32x4_sub(one, f32x4_mul(f32x4_mul(poly, t), e));
            // Copy sign bit from x to y
            let signed_y = v128_or(y, v128_and(x, sign_mask));
            v128_store(out.add(i) as *mut v128, signed_y);
            i += 4;
        }
        while i < len {
            let x = *inp.add(i);
            let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
            let ax = if x < 0.0 { -x } else { x };
            let t = 1.0 / (1.0 + 0.3275911 * ax);
            let y = 1.0
                - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                    + 0.254829592)
                    * t
                    * exp_f32(-ax * ax);
            *out.add(i) = sign * y;
            i += 1;
        }
    }
}

/// Elementwise binary op with scalar b in WASM-SIMD: kind 0=add,1=sub,2=mul,3=div
#[no_mangle]
pub unsafe extern "C" fn binary_scalar_f32(
    a: *const f32,
    bval: f32,
    out: *mut f32,
    len: usize,
    kind: u32,
) {
    let mut i = 0usize;
    let vb = f32x4_splat(bval);
    if kind == 0 {
        while i + 4 <= len {
            v128_store(
                out.add(i) as *mut v128,
                f32x4_add(v128_load(a.add(i) as *const v128), vb),
            );
            i += 4;
        }
        while i < len {
            *out.add(i) = *a.add(i) + bval;
            i += 1;
        }
    } else if kind == 1 {
        while i + 4 <= len {
            v128_store(
                out.add(i) as *mut v128,
                f32x4_sub(v128_load(a.add(i) as *const v128), vb),
            );
            i += 4;
        }
        while i < len {
            *out.add(i) = *a.add(i) - bval;
            i += 1;
        }
    } else if kind == 2 {
        while i + 4 <= len {
            v128_store(
                out.add(i) as *mut v128,
                f32x4_mul(v128_load(a.add(i) as *const v128), vb),
            );
            i += 4;
        }
        while i < len {
            *out.add(i) = *a.add(i) * bval;
            i += 1;
        }
    } else {
        let inv = f32x4_splat(1.0 / bval);
        while i + 4 <= len {
            v128_store(
                out.add(i) as *mut v128,
                f32x4_mul(v128_load(a.add(i) as *const v128), inv),
            );
            i += 4;
        }
        while i < len {
            *out.add(i) = *a.add(i) / bval;
            i += 1;
        }
    }
}

/// NCHW channel-broadcast binary op in WASM-SIMD: [B, C, HW] op [B_or_1, C, 1, 1]
#[no_mangle]
pub unsafe extern "C" fn binary_ch_f32(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    batch: usize,
    channels: usize,
    hw: usize,
    b_has_batch: u32,
    kind: u32,
) {
    for bi in 0..batch {
        for c in 0..channels {
            let bval = *b.add(if b_has_batch != 0 {
                bi * channels + c
            } else {
                c
            });
            let base = (bi * channels + c) * hw;
            binary_scalar_f32(a.add(base), bval, out.add(base), hw, kind);
        }
    }
}

/// Elementwise same-shape binary op in WASM-SIMD:
/// kind: 0=add, 1=sub, 2=mul, 3=div
#[no_mangle]
pub unsafe extern "C" fn binary_same_f32(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    len: usize,
    kind: u32,
) {
    let mut i = 0usize;
    if kind == 0 {
        while i + 4 <= len {
            let va = v128_load(a.add(i) as *const v128);
            let vb = v128_load(b.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, f32x4_add(va, vb));
            i += 4;
        }
        while i < len {
            *out.add(i) = *a.add(i) + *b.add(i);
            i += 1;
        }
    } else if kind == 1 {
        while i + 4 <= len {
            let va = v128_load(a.add(i) as *const v128);
            let vb = v128_load(b.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, f32x4_sub(va, vb));
            i += 4;
        }
        while i < len {
            *out.add(i) = *a.add(i) - *b.add(i);
            i += 1;
        }
    } else if kind == 2 {
        while i + 4 <= len {
            let va = v128_load(a.add(i) as *const v128);
            let vb = v128_load(b.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, f32x4_mul(va, vb));
            i += 4;
        }
        while i < len {
            *out.add(i) = *a.add(i) * *b.add(i);
            i += 1;
        }
    } else {
        while i + 4 <= len {
            let va = v128_load(a.add(i) as *const v128);
            let vb = v128_load(b.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, f32x4_div(va, vb));
            i += 4;
        }
        while i < len {
            *out.add(i) = *a.add(i) / *b.add(i);
            i += 1;
        }
    }
}

/// ConvTranspose2D NCHW (batch=1) in Rust WASM-SIMD (with optional fused activation).
#[no_mangle]
pub unsafe extern "C" fn conv_transpose2d_f32(
    inp: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    out_c: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
    has_bias: u32,
    act: u32,
) {
    let out_hw = out_h * out_w;
    let in_hw = in_h * in_w;
    for oc in 0..out_c {
        let bval = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
        let o_oc = out.add(oc * out_hw);
        let bv = f32x4_splat(bval);
        let mut i = 0usize;
        while i + 4 <= out_hw {
            v128_store(o_oc.add(i) as *mut v128, bv);
            i += 4;
        }
        while i < out_hw {
            *o_oc.add(i) = bval;
            i += 1;
        }
    }

    if kh == 2 && kw == 2 && sh == 2 && sw == 2 && pt == 0 && pl == 0 {
        // Non-overlapping 2x2/stride-2 transpose convolution. For four adjacent
        // input columns, keep even/odd output-column accumulators in registers
        // across the input-channel reduction, then interleave them into the two
        // contiguous output vectors they represent.
        let iw4 = in_w & !3;
        let mut oc = 0usize;
        while oc + 4 <= out_c {
            for iy in 0..in_h {
                for ky in 0..2 {
                    let oy = iy * 2 + ky;
                    let mut ix = 0usize;
                    while ix < iw4 {
                        let mut e0 = f32x4_splat(0.0);
                        let mut o0 = e0;
                        let mut e1 = e0;
                        let mut o1 = e0;
                        let mut e2 = e0;
                        let mut o2 = e0;
                        let mut e3 = e0;
                        let mut o3 = e0;
                        for ic in 0..in_c {
                            let xv = v128_load(inp.add(ic * in_hw + iy * in_w + ix) as *const v128);
                            let wb0 = weight.add((ic * out_c + oc) * 4 + ky * 2);
                            let wb1 = weight.add((ic * out_c + oc + 1) * 4 + ky * 2);
                            let wb2 = weight.add((ic * out_c + oc + 2) * 4 + ky * 2);
                            let wb3 = weight.add((ic * out_c + oc + 3) * 4 + ky * 2);
                            let we0 = f32x4_splat(*wb0);
                            let wo0 = f32x4_splat(*wb0.add(1));
                            e0 = madd_f32x4(xv, we0, e0);
                            o0 = madd_f32x4(xv, wo0, o0);
                            let we1 = f32x4_splat(*wb1);
                            let wo1 = f32x4_splat(*wb1.add(1));
                            e1 = madd_f32x4(xv, we1, e1);
                            o1 = madd_f32x4(xv, wo1, o1);
                            let we2 = f32x4_splat(*wb2);
                            let wo2 = f32x4_splat(*wb2.add(1));
                            e2 = madd_f32x4(xv, we2, e2);
                            o2 = madd_f32x4(xv, wo2, o2);
                            let we3 = f32x4_splat(*wb3);
                            let wo3 = f32x4_splat(*wb3.add(1));
                            e3 = madd_f32x4(xv, we3, e3);
                            o3 = madd_f32x4(xv, wo3, o3);
                        }
                        let ox = ix * 2;
                        let rows = [
                            (out.add(oc * out_hw + oy * out_w + ox), e0, o0),
                            (out.add((oc + 1) * out_hw + oy * out_w + ox), e1, o1),
                            (out.add((oc + 2) * out_hw + oy * out_w + ox), e2, o2),
                            (out.add((oc + 3) * out_hw + oy * out_w + ox), e3, o3),
                        ];
                        for (orow, ev, od) in rows {
                            let lo = i32x4_shuffle::<0, 4, 1, 5>(ev, od);
                            let hi = i32x4_shuffle::<2, 6, 3, 7>(ev, od);
                            let old0 = v128_load(orow as *const v128);
                            let old1 = v128_load(orow.add(4) as *const v128);
                            v128_store(orow as *mut v128, f32x4_add(old0, lo));
                            v128_store(orow.add(4) as *mut v128, f32x4_add(old1, hi));
                        }
                        ix += 4;
                    }
                    while ix < in_w {
                        for ic in 0..in_c {
                            let xv = *inp.add(ic * in_hw + iy * in_w + ix);
                            for rr in 0..4 {
                                let wb = weight.add((ic * out_c + oc + rr) * 4 + ky * 2);
                                let orow = out.add((oc + rr) * out_hw + oy * out_w);
                                *orow.add(ix * 2) += xv * *wb;
                                *orow.add(ix * 2 + 1) += xv * *wb.add(1);
                            }
                        }
                        ix += 1;
                    }
                }
            }
            oc += 4;
        }

        // Output-channel tail, vectorized one channel at a time.
        while oc < out_c {
            for iy in 0..in_h {
                for ky in 0..2 {
                    let oy = iy * 2 + ky;
                    let mut ix = 0usize;
                    while ix < iw4 {
                        let mut ev = f32x4_splat(0.0);
                        let mut od = ev;
                        for ic in 0..in_c {
                            let xv = v128_load(inp.add(ic * in_hw + iy * in_w + ix) as *const v128);
                            let wb = weight.add((ic * out_c + oc) * 4 + ky * 2);
                            ev = madd_f32x4(xv, f32x4_splat(*wb), ev);
                            od = madd_f32x4(xv, f32x4_splat(*wb.add(1)), od);
                        }
                        let orow = out.add(oc * out_hw + oy * out_w + ix * 2);
                        let lo = i32x4_shuffle::<0, 4, 1, 5>(ev, od);
                        let hi = i32x4_shuffle::<2, 6, 3, 7>(ev, od);
                        v128_store(
                            orow as *mut v128,
                            f32x4_add(v128_load(orow as *const v128), lo),
                        );
                        v128_store(
                            orow.add(4) as *mut v128,
                            f32x4_add(v128_load(orow.add(4) as *const v128), hi),
                        );
                        ix += 4;
                    }
                    while ix < in_w {
                        for ic in 0..in_c {
                            let xv = *inp.add(ic * in_hw + iy * in_w + ix);
                            let wb = weight.add((ic * out_c + oc) * 4 + ky * 2);
                            let orow = out.add(oc * out_hw + oy * out_w);
                            *orow.add(ix * 2) += xv * *wb;
                            *orow.add(ix * 2 + 1) += xv * *wb.add(1);
                        }
                        ix += 1;
                    }
                }
            }
            oc += 1;
        }

        if act != 0 {
            let total = out_c * out_hw;
            let kind = match act {
                1 => 0,
                2 => 2,
                3 => 4,
                _ => 1,
            };
            unary_f32(out, out, total, kind, 1.0 / 6.0, 0.5);
        }
        return;
    }

    for ic in 0..in_c {
        let i_ic = inp.add(ic * in_hw);
        for oc in 0..out_c {
            let w_base = weight.add((ic * out_c + oc) * kh * kw);
            let o_oc = out.add(oc * out_hw);
            for iy in 0..in_h {
                let i_row = i_ic.add(iy * in_w);
                for ky in 0..kh {
                    let oy_s = (iy * sh + ky) as isize - pt as isize;
                    if oy_s < 0 || oy_s >= out_h as isize {
                        continue;
                    }
                    let o_row = o_oc.add((oy_s as usize) * out_w);
                    for kx in 0..kw {
                        let wv = *w_base.add(ky * kw + kx);
                        if wv == 0.0 {
                            continue;
                        }
                        let off = kx as isize - pl as isize;
                        for ix in 0..in_w {
                            let ox_s = (ix * sw) as isize + off;
                            if ox_s >= 0 && ox_s < out_w as isize {
                                *o_row.add(ox_s as usize) += *i_row.add(ix) * wv;
                            }
                        }
                    }
                }
            }
        }
    }

    if act != 0 {
        let total = out_c * out_hw;
        let kind = match act {
            1 => 0, // relu
            2 => 2, // hardswish
            3 => 4, // gelu
            _ => 1, // sigmoid
        };
        unary_f32(out, out, total, kind, 1.0 / 6.0, 0.5);
    }
}

/// Nearest-neighbor 2D resize NCHW (fast SIMD128 path for 2x integer upsampling).
#[no_mangle]
pub unsafe extern "C" fn resize_nearest_f32(
    inp: *const f32,
    out: *mut f32,
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    if out_h == in_h * 2 && out_w == in_w * 2 {
        let in_w4 = in_w & !3;
        for c in 0..channels {
            let ic_base = inp.add(c * in_hw);
            let oc_base = out.add(c * out_hw);
            for iy in 0..in_h {
                let i_row = ic_base.add(iy * in_w);
                let o_row0 = oc_base.add((iy * 2) * out_w);
                let o_row1 = o_row0.add(out_w);
                let mut ix = 0usize;
                while ix < in_w4 {
                    let v = v128_load(i_row.add(ix) as *const v128);
                    let lo = i32x4_shuffle::<0, 0, 1, 1>(v, v);
                    let hi = i32x4_shuffle::<2, 2, 3, 3>(v, v);
                    let ox = ix * 2;
                    v128_store(o_row0.add(ox) as *mut v128, lo);
                    v128_store(o_row0.add(ox + 4) as *mut v128, hi);
                    v128_store(o_row1.add(ox) as *mut v128, lo);
                    v128_store(o_row1.add(ox + 4) as *mut v128, hi);
                    ix += 4;
                }
                while ix < in_w {
                    let val = *i_row.add(ix);
                    let ox = ix * 2;
                    *o_row0.add(ox) = val;
                    *o_row0.add(ox + 1) = val;
                    *o_row1.add(ox) = val;
                    *o_row1.add(ox + 1) = val;
                    ix += 1;
                }
            }
        }
        return;
    }
    for c in 0..channels {
        let ic_base = inp.add(c * in_hw);
        let oc_base = out.add(c * out_hw);
        for oy in 0..out_h {
            let iy = (oy * in_h) / out_h;
            let i_row = ic_base.add(iy * in_w);
            let o_row = oc_base.add(oy * out_w);
            for ox in 0..out_w {
                let ix = (ox * in_w) / out_w;
                *o_row.add(ox) = *i_row.add(ix);
            }
        }
    }
}

/// Batched AveragePool2D NCHW in Rust WASM. Vectorizes across output columns
/// when the full kernel footprint is in bounds; edges use exact scalar masking.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn avg_pool2d_f32(
    inp: *const f32,
    out: *mut f32,
    batch_c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    for bc in 0..batch_c {
        let i_bc = inp.add(bc * in_hw);
        let o_bc = out.add(bc * out_hw);
        for oy in 0..out_h {
            let o_row = o_bc.add(oy * out_w);
            let mut ox = 0usize;
            while ox < out_w {
                let lanes = if ox + 8 <= out_w { 8 } else { out_w - ox };
                let x_min = (ox * sw) as isize - pl as isize;
                let x_max_used = ((ox + lanes - 1) * sw + kw - 1) as isize - pl as isize;
                let x_max_load = if sw == 2 { x_max_used + 1 } else { x_max_used };
                let y_min = (oy * sh) as isize - pt as isize;
                let y_max = (oy * sh + kh - 1) as isize - pt as isize;
                let interior = lanes == 8
                    && (sw == 1 || sw == 2)
                    && x_min >= 0
                    && x_max_load < in_w as isize
                    && y_min >= 0
                    && y_max < in_h as isize;
                if interior {
                    let mut acc0 = f32x4_splat(0.0);
                    let mut acc1 = acc0;
                    for ky in 0..kh {
                        let iy = oy * sh + ky - pt;
                        let row = i_bc.add(iy * in_w + ox * sw - pl);
                        for kx in 0..kw {
                            let (v0, v1) = if sw == 1 {
                                (
                                    v128_load(row.add(kx) as *const v128),
                                    v128_load(row.add(kx + 4) as *const v128),
                                )
                            } else {
                                load_strided8_f32(row.add(kx), 2)
                            };
                            acc0 = f32x4_add(acc0, v0);
                            acc1 = f32x4_add(acc1, v1);
                        }
                    }
                    let scale = f32x4_splat(1.0 / (kh * kw) as f32);
                    v128_store(o_row.add(ox) as *mut v128, f32x4_mul(acc0, scale));
                    v128_store(o_row.add(ox + 4) as *mut v128, f32x4_mul(acc1, scale));
                    ox += 8;
                    continue;
                }
                for lane in 0..lanes {
                    let xout = ox + lane;
                    let mut sum = 0.0f32;
                    let mut count = 0usize;
                    for ky in 0..kh {
                        let iy_s = (oy * sh + ky) as isize - pt as isize;
                        if iy_s < 0 || iy_s >= in_h as isize {
                            continue;
                        }
                        let row = i_bc.add((iy_s as usize) * in_w);
                        for kx in 0..kw {
                            let ix_s = (xout * sw + kx) as isize - pl as isize;
                            if ix_s >= 0 && ix_s < in_w as isize {
                                sum += *row.add(ix_s as usize);
                                count += 1;
                            }
                        }
                    }
                    *o_row.add(xout) = sum / count.max(1) as f32;
                }
                ox += lanes;
            }
        }
    }
}

/// Batched MaxPool2D NCHW in Rust WASM.
#[no_mangle]
pub unsafe extern "C" fn max_pool2d_f32(
    inp: *const f32,
    out: *mut f32,
    batch_c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    for bc in 0..batch_c {
        let i_bc = inp.add(bc * in_hw);
        let o_bc = out.add(bc * out_hw);
        for oy in 0..out_h {
            let o_row = o_bc.add(oy * out_w);
            let mut ox = 0usize;
            while ox < out_w {
                let lanes = if ox + 8 <= out_w { 8 } else { out_w - ox };
                let x_min = (ox * sw) as isize - pl as isize;
                let x_max = ((ox + lanes - 1) * sw + kw - 1) as isize - pl as isize;
                let y_min = (oy * sh) as isize - pt as isize;
                let y_max = (oy * sh + kh - 1) as isize - pt as isize;
                let x_max_load = if sw == 2 { x_max + 1 } else { x_max };
                let interior = lanes == 8
                    && (sw == 1 || sw == 2)
                    && x_min >= 0
                    && x_max_load < in_w as isize
                    && y_min >= 0
                    && y_max < in_h as isize;
                if interior {
                    let mut best0 = f32x4_splat(-3.4e38);
                    let mut best1 = best0;
                    for ky in 0..kh {
                        let iy = oy * sh + ky - pt;
                        let row = i_bc.add(iy * in_w + ox * sw - pl);
                        for kx in 0..kw {
                            let (v0, v1) = if sw == 1 {
                                (
                                    v128_load(row.add(kx) as *const v128),
                                    v128_load(row.add(kx + 4) as *const v128),
                                )
                            } else {
                                load_strided8_f32(row.add(kx), 2)
                            };
                            best0 = f32x4_pmax(best0, v0);
                            best1 = f32x4_pmax(best1, v1);
                        }
                    }
                    v128_store(o_row.add(ox) as *mut v128, best0);
                    v128_store(o_row.add(ox + 4) as *mut v128, best1);
                    ox += 8;
                    continue;
                }
                for lane in 0..lanes {
                    let xout = ox + lane;
                    let mut best = -3.4e38f32;
                    for ky in 0..kh {
                        let iy_s = (oy * sh + ky) as isize - pt as isize;
                        if iy_s < 0 || iy_s >= in_h as isize {
                            continue;
                        }
                        let i_row = i_bc.add((iy_s as usize) * in_w);
                        for kx in 0..kw {
                            let ix_s = (xout * sw + kx) as isize - pl as isize;
                            if ix_s >= 0 && ix_s < in_w as isize {
                                let v = *i_row.add(ix_s as usize);
                                if v > best {
                                    best = v;
                                }
                            }
                        }
                    }
                    *o_row.add(xout) = best;
                }
                ox += lanes;
            }
        }
    }
}
