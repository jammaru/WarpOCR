#![no_std]

use core::alloc::{GlobalAlloc, Layout};
use core::arch::wasm32::*;
use core::panic::PanicInfo;

// Tiny bump/free-list allocator? Even simpler: linear-memory bump allocator with reset!
// Host allocates persistent buffers once per session, so a simple aligned bump allocator
// keeps the .wasm binary under ~15 KB with zero std/dlmalloc bloat.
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
        1 => if x > 0.0 { x } else { 0.0 },
        2 => {
            let t = (x + 3.0) * (1.0 / 6.0);
            let h = if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t };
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
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let bits = ((n + 127) as u32) << 23;
    p * f32::from_bits(bits)
}

/// Batched 1x1 pointwise Conv2D with 4x8 register-blocked WASM SIMD128 microkernel.
/// Reuses each loaded input vector across 4 output channels (4x less input bandwidth)
/// and processes 8 spatial pixels (2 x f32x4) per inner step.
#[no_mangle]
pub unsafe extern "C" fn conv1x1_nchw_f32(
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
) {
    let spatial8 = spatial & !7;
    let spatial4 = spatial & !3;
    let oc4 = out_c & !3;
    let zero = f32x4_splat(0.0);

    for b in 0..batch {
        let inp_b = inp.add(b * in_c * spatial);
        let out_b = out.add(b * out_c * spatial);

        // 4 output channels x 8 spatial pixels microkernel
        let mut oc = 0usize;
        while oc < oc4 {
            let b0 = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
            let b1 = if has_bias != 0 { *bias.add(oc + 1) } else { 0.0 };
            let b2 = if has_bias != 0 { *bias.add(oc + 2) } else { 0.0 };
            let b3 = if has_bias != 0 { *bias.add(oc + 3) } else { 0.0 };
            let w0 = weight.add(oc * in_c);
            let w1 = weight.add((oc + 1) * in_c);
            let w2 = weight.add((oc + 2) * in_c);
            let w3 = weight.add((oc + 3) * in_c);
            let o0 = out_b.add(oc * spatial);
            let o1 = out_b.add((oc + 1) * spatial);
            let o2 = out_b.add((oc + 2) * spatial);
            let o3 = out_b.add((oc + 3) * spatial);

            let mut s = 0usize;
            while s < spatial8 {
                let mut c00 = f32x4_splat(b0);
                let mut c01 = c00;
                let mut c10 = f32x4_splat(b1);
                let mut c11 = c10;
                let mut c20 = f32x4_splat(b2);
                let mut c21 = c20;
                let mut c30 = f32x4_splat(b3);
                let mut c31 = c30;

                for ic in 0..in_c {
                    let ip = inp_b.add(ic * spatial + s);
                    let x0 = v128_load(ip as *const v128);
                    let x1 = v128_load(ip.add(4) as *const v128);

                    let wv0 = f32x4_splat(*w0.add(ic));
                    c00 = f32x4_add(c00, f32x4_mul(x0, wv0));
                    c01 = f32x4_add(c01, f32x4_mul(x1, wv0));

                    let wv1 = f32x4_splat(*w1.add(ic));
                    c10 = f32x4_add(c10, f32x4_mul(x0, wv1));
                    c11 = f32x4_add(c11, f32x4_mul(x1, wv1));

                    let wv2 = f32x4_splat(*w2.add(ic));
                    c20 = f32x4_add(c20, f32x4_mul(x0, wv2));
                    c21 = f32x4_add(c21, f32x4_mul(x1, wv2));

                    let wv3 = f32x4_splat(*w3.add(ic));
                    c30 = f32x4_add(c30, f32x4_mul(x0, wv3));
                    c31 = f32x4_add(c31, f32x4_mul(x1, wv3));
                }

                if act == 0 {
                    v128_store(o0.add(s) as *mut v128, c00);
                    v128_store(o0.add(s + 4) as *mut v128, c01);
                    v128_store(o1.add(s) as *mut v128, c10);
                    v128_store(o1.add(s + 4) as *mut v128, c11);
                    v128_store(o2.add(s) as *mut v128, c20);
                    v128_store(o2.add(s + 4) as *mut v128, c21);
                    v128_store(o3.add(s) as *mut v128, c30);
                    v128_store(o3.add(s + 4) as *mut v128, c31);
                } else if act == 1 {
                    v128_store(o0.add(s) as *mut v128, f32x4_pmax(c00, zero));
                    v128_store(o0.add(s + 4) as *mut v128, f32x4_pmax(c01, zero));
                    v128_store(o1.add(s) as *mut v128, f32x4_pmax(c10, zero));
                    v128_store(o1.add(s + 4) as *mut v128, f32x4_pmax(c11, zero));
                    v128_store(o2.add(s) as *mut v128, f32x4_pmax(c20, zero));
                    v128_store(o2.add(s + 4) as *mut v128, f32x4_pmax(c21, zero));
                    v128_store(o3.add(s) as *mut v128, f32x4_pmax(c30, zero));
                    v128_store(o3.add(s + 4) as *mut v128, f32x4_pmax(c31, zero));
                } else if act == 2 {
                    // Vectorized HardSwish: x * clamp((x + 3) / 6, 0, 1)
                    let three = f32x4_splat(3.0);
                    let inv6 = f32x4_splat(1.0 / 6.0);
                    let one = f32x4_splat(1.0);
                    let hs = |v: v128| {
                        let h = f32x4_pmin(f32x4_pmax(f32x4_mul(f32x4_add(v, three), inv6), zero), one);
                        f32x4_mul(v, h)
                    };
                    v128_store(o0.add(s) as *mut v128, hs(c00));
                    v128_store(o0.add(s + 4) as *mut v128, hs(c01));
                    v128_store(o1.add(s) as *mut v128, hs(c10));
                    v128_store(o1.add(s + 4) as *mut v128, hs(c11));
                    v128_store(o2.add(s) as *mut v128, hs(c20));
                    v128_store(o2.add(s + 4) as *mut v128, hs(c21));
                    v128_store(o3.add(s) as *mut v128, hs(c30));
                    v128_store(o3.add(s + 4) as *mut v128, hs(c31));
                } else {
                    let store_act = |dst: *mut f32, v0: v128, v1: v128| {
                        let mut tmp = [0.0f32; 8];
                        v128_store(tmp.as_mut_ptr() as *mut v128, v0);
                        v128_store(tmp.as_mut_ptr().add(4) as *mut v128, v1);
                        for i in 0..8 {
                            *dst.add(i) = apply_act(tmp[i], act);
                        }
                    };
                    store_act(o0.add(s), c00, c01);
                    store_act(o1.add(s), c10, c11);
                    store_act(o2.add(s), c20, c21);
                    store_act(o3.add(s), c30, c31);
                }
                s += 8;
            }

            // Spatial tail (<8)
            for c_off in 0..4 {
                let bval = if has_bias != 0 { *bias.add(oc + c_off) } else { 0.0 };
                let w_row = weight.add((oc + c_off) * in_c);
                let out_row = out_b.add((oc + c_off) * spatial);
                let mut st = s;
                while st < spatial {
                    let mut acc = bval;
                    for ic in 0..in_c {
                        acc += *inp_b.add(ic * spatial + st) * *w_row.add(ic);
                    }
                    *out_row.add(st) = apply_act(acc, act);
                    st += 1;
                }
            }
            oc += 4;
        }

        // Remaining output channels (<4)
        while oc < out_c {
            let bval = if has_bias != 0 { *bias.add(oc) } else { 0.0 };
            let out_row = out_b.add(oc * spatial);
            let w_row = weight.add(oc * in_c);
            let mut s = 0usize;
            while s < spatial4 {
                let mut acc = f32x4_splat(bval);
                for ic in 0..in_c {
                    let wv = f32x4_splat(*w_row.add(ic));
                    let xv = v128_load(inp_b.add(ic * spatial + s) as *const v128);
                    acc = f32x4_add(acc, f32x4_mul(xv, wv));
                }
                if act == 0 {
                    v128_store(out_row.add(s) as *mut v128, acc);
                } else if act == 1 {
                    v128_store(out_row.add(s) as *mut v128, f32x4_pmax(acc, zero));
                } else {
                    let mut tmp = [0.0f32; 4];
                    v128_store(tmp.as_mut_ptr() as *mut v128, acc);
                    for i in 0..4 {
                        *out_row.add(s + i) = apply_act(tmp[i], act);
                    }
                }
                s += 4;
            }
            while s < spatial {
                let mut acc = bval;
                for ic in 0..in_c {
                    acc += *inp_b.add(ic * spatial + s) * *w_row.add(ic);
                }
                *out_row.add(s) = apply_act(acc, act);
                s += 1;
            }
            oc += 1;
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
                                        f32x4_add(ov, f32x4_mul(xv, wv)),
                                    );
                                    ox += 4;
                                }
                                while ox < ox_end {
                                    let ix = (ox as isize + k_off) as usize;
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

                if act != 0 {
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
    let n4 = n & !3;
    for ba in 0..batch {
        let a_b = a.add(ba * m * k);
        let b_b = if b_has_batch != 0 {
            b.add(ba * k * n)
        } else {
            b
        };
        let o_b = out.add(ba * m * n);

        for r in 0..m {
            let o_row = o_b.add(r * n);
            for c in 0..n {
                *o_row.add(c) = 0.0;
            }
            for kk in 0..k {
                let av = *a_b.add(r * k + kk);
                let av4 = f32x4_splat(av);
                let b_row = b_b.add(kk * n);
                let mut c = 0usize;
                while c < n4 {
                    let bv = v128_load(b_row.add(c) as *const v128);
                    let ov = v128_load(o_row.add(c) as *const v128);
                    v128_store(o_row.add(c) as *mut v128, f32x4_add(ov, f32x4_mul(av4, bv)));
                    c += 4;
                }
                while c < n {
                    *o_row.add(c) += av * *b_row.add(c);
                    c += 1;
                }
            }
        }
    }
}

/// Fused CTC ArgMax: [bt, hidden] x [hidden, num_classes] + bias -> [bt, 2] (u32 classId, f32 prob)
/// Zero [bt, num_classes] intermediate tensor allocation!
#[no_mangle]
pub unsafe extern "C" fn fused_ctc_argmax_f32(
    feat: *const f32,
    weight: *const f32,
    bias: *const f32,
    out_ids: *mut u32,
    out_probs: *mut f32,
    logits_scratch: *mut f32,
    bt: usize,
    hidden: usize,
    num_classes: usize,
) {
    let c4 = num_classes & !3;
    for t in 0..bt {
        let f_row = feat.add(t * hidden);
        // Copy bias into logits_scratch
        let mut c = 0usize;
        while c < c4 {
            let bv = v128_load(bias.add(c) as *const v128);
            v128_store(logits_scratch.add(c) as *mut v128, bv);
            c += 4;
        }
        while c < num_classes {
            *logits_scratch.add(c) = *bias.add(c);
            c += 1;
        }

        // Accumulate feat[t, k] * weight[k, :] with SIMD128
        for k in 0..hidden {
            let fv = *f_row.add(k);
            if fv == 0.0 {
                continue;
            }
            let fv4 = f32x4_splat(fv);
            let w_row = weight.add(k * num_classes);
            let mut cc = 0usize;
            while cc < c4 {
                let wv = v128_load(w_row.add(cc) as *const v128);
                let lv = v128_load(logits_scratch.add(cc) as *const v128);
                v128_store(
                    logits_scratch.add(cc) as *mut v128,
                    f32x4_add(lv, f32x4_mul(fv4, wv)),
                );
                cc += 4;
            }
            while cc < num_classes {
                *logits_scratch.add(cc) += fv * *w_row.add(cc);
                cc += 1;
            }
        }

        // Find max logit & argmax + softmax sum
        let mut best_val = -3.4e38f32;
        let mut best_id = 0u32;
        for cc in 0..num_classes {
            let v = *logits_scratch.add(cc);
            if v > best_val {
                best_val = v;
                best_id = cc as u32;
            }
        }
        let mut sum_exp = 0.0f32;
        for cc in 0..num_classes {
            sum_exp += exp_f32(*logits_scratch.add(cc) - best_val);
        }
        *out_ids.add(t) = best_id;
        *out_probs.add(t) = 1.0 / sum_exp;
    }
}
