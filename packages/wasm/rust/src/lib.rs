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

                let mut ic = 0usize;
                let in_c2 = in_c & !1;
                while ic < in_c2 {
                    let ip0 = inp_b.add(ic * spatial + s);
                    let x00 = v128_load(ip0 as *const v128);
                    let x01 = v128_load(ip0.add(4) as *const v128);

                    let wv0 = f32x4_splat(*w0.add(ic));
                    c00 = f32x4_add(c00, f32x4_mul(x00, wv0));
                    c01 = f32x4_add(c01, f32x4_mul(x01, wv0));
                    let wv1 = f32x4_splat(*w1.add(ic));
                    c10 = f32x4_add(c10, f32x4_mul(x00, wv1));
                    c11 = f32x4_add(c11, f32x4_mul(x01, wv1));
                    let wv2 = f32x4_splat(*w2.add(ic));
                    c20 = f32x4_add(c20, f32x4_mul(x00, wv2));
                    c21 = f32x4_add(c21, f32x4_mul(x01, wv2));
                    let wv3 = f32x4_splat(*w3.add(ic));
                    c30 = f32x4_add(c30, f32x4_mul(x00, wv3));
                    c31 = f32x4_add(c31, f32x4_mul(x01, wv3));

                    let ip1 = ip0.add(spatial);
                    let x10 = v128_load(ip1 as *const v128);
                    let x11 = v128_load(ip1.add(4) as *const v128);

                    let wv0b = f32x4_splat(*w0.add(ic + 1));
                    c00 = f32x4_add(c00, f32x4_mul(x10, wv0b));
                    c01 = f32x4_add(c01, f32x4_mul(x11, wv0b));
                    let wv1b = f32x4_splat(*w1.add(ic + 1));
                    c10 = f32x4_add(c10, f32x4_mul(x10, wv1b));
                    c11 = f32x4_add(c11, f32x4_mul(x11, wv1b));
                    let wv2b = f32x4_splat(*w2.add(ic + 1));
                    c20 = f32x4_add(c20, f32x4_mul(x10, wv2b));
                    c21 = f32x4_add(c21, f32x4_mul(x11, wv2b));
                    let wv3b = f32x4_splat(*w3.add(ic + 1));
                    c30 = f32x4_add(c30, f32x4_mul(x10, wv3b));
                    c31 = f32x4_add(c31, f32x4_mul(x11, wv3b));
                    ic += 2;
                }
                while ic < in_c {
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
                    ic += 1;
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
                } else if act == 3 {
                    // Vectorized GELU: x / (1 + exp(-2 * 0.7978845608 * (x + 0.044715 * x^3)))
                    let one = f32x4_splat(1.0);
                    let c1 = f32x4_splat(-1.5957691216);
                    let c2 = f32x4_splat(0.044715);
                    let gelu = |v: v128| {
                        let v3 = f32x4_mul(f32x4_mul(v, v), v);
                        let e = exp_f32x4(f32x4_mul(c1, f32x4_add(v, f32x4_mul(c2, v3))));
                        f32x4_div(v, f32x4_add(one, e))
                    };
                    v128_store(o0.add(s) as *mut v128, gelu(c00));
                    v128_store(o0.add(s + 4) as *mut v128, gelu(c01));
                    v128_store(o1.add(s) as *mut v128, gelu(c10));
                    v128_store(o1.add(s + 4) as *mut v128, gelu(c11));
                    v128_store(o2.add(s) as *mut v128, gelu(c20));
                    v128_store(o2.add(s + 4) as *mut v128, gelu(c21));
                    v128_store(o3.add(s) as *mut v128, gelu(c30));
                    v128_store(o3.add(s + 4) as *mut v128, gelu(c31));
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
                            } else if sw == 2 {
                                // SIMD128 stride-2 gather via i32x4_shuffle::<0, 2, 4, 6>
                                let ox_start = if k_off < 0 { ((-k_off + 1) / 2) as usize } else { 0 };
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
                                            f32x4_add(ov, f32x4_mul(xv, wv)),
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
        let mut sum_v = f32x4_splat(0.0);
        let max_v = f32x4_splat(best_val);
        let mut cc = 0usize;
        while cc < c4 {
            let lv = v128_load(logits_scratch.add(cc) as *const v128);
            sum_v = f32x4_add(sum_v, exp_f32x4(f32x4_sub(lv, max_v)));
            cc += 4;
        }
        let mut tmp = [0.0f32; 4];
        v128_store(tmp.as_mut_ptr() as *mut v128, sum_v);
        let mut sum_exp = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        while cc < num_classes {
            sum_exp += exp_f32(*logits_scratch.add(cc) - best_val);
            cc += 1;
        }
        *out_ids.add(t) = best_id;
        *out_probs.add(t) = 1.0 / sum_exp;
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
            if h < 0.0 { h = 0.0; } else if h > 1.0 { h = 1.0; }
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
            if h < 0.0 { h = 0.0; } else if h > 1.0 { h = 1.0; }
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
        let half = f32x4_splat(0.5);
        let c1 = f32x4_splat(0.7978845608);
        let c2 = f32x4_splat(0.044715);
        let m2 = f32x4_splat(-2.0);
        while i + 4 <= len {
            let x = v128_load(inp.add(i) as *const v128);
            let x3 = f32x4_mul(f32x4_mul(x, x), x);
            let inner = f32x4_mul(c1, f32x4_add(x, f32x4_mul(c2, x3)));
            // tanh(u) = (1 - exp(-2u)) / (1 + exp(-2u)) => 0.5 * x * (1 + tanh(u)) = x / (1 + exp(-2u))
            let e = exp_f32x4(f32x4_mul(m2, inner));
            let res = f32x4_div(x, f32x4_add(one, e));
            let _ = half;
            v128_store(out.add(i) as *mut v128, res);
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
            let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp_f32(-ax * ax);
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
            v128_store(out.add(i) as *mut v128, f32x4_add(v128_load(a.add(i) as *const v128), vb));
            i += 4;
        }
        while i < len { *out.add(i) = *a.add(i) + bval; i += 1; }
    } else if kind == 1 {
        while i + 4 <= len {
            v128_store(out.add(i) as *mut v128, f32x4_sub(v128_load(a.add(i) as *const v128), vb));
            i += 4;
        }
        while i < len { *out.add(i) = *a.add(i) - bval; i += 1; }
    } else if kind == 2 {
        while i + 4 <= len {
            v128_store(out.add(i) as *mut v128, f32x4_mul(v128_load(a.add(i) as *const v128), vb));
            i += 4;
        }
        while i < len { *out.add(i) = *a.add(i) * bval; i += 1; }
    } else {
        let inv = f32x4_splat(1.0 / bval);
        while i + 4 <= len {
            v128_store(out.add(i) as *mut v128, f32x4_mul(v128_load(a.add(i) as *const v128), inv));
            i += 4;
        }
        while i < len { *out.add(i) = *a.add(i) / bval; i += 1; }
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
            let bval = *b.add(if b_has_batch != 0 { bi * channels + c } else { c });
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
        while i < len { *out.add(i) = *a.add(i) + *b.add(i); i += 1; }
    } else if kind == 1 {
        while i + 4 <= len {
            let va = v128_load(a.add(i) as *const v128);
            let vb = v128_load(b.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, f32x4_sub(va, vb));
            i += 4;
        }
        while i < len { *out.add(i) = *a.add(i) - *b.add(i); i += 1; }
    } else if kind == 2 {
        while i + 4 <= len {
            let va = v128_load(a.add(i) as *const v128);
            let vb = v128_load(b.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, f32x4_mul(va, vb));
            i += 4;
        }
        while i < len { *out.add(i) = *a.add(i) * *b.add(i); i += 1; }
    } else {
        while i + 4 <= len {
            let va = v128_load(a.add(i) as *const v128);
            let vb = v128_load(b.add(i) as *const v128);
            v128_store(out.add(i) as *mut v128, f32x4_div(va, vb));
            i += 4;
        }
        while i < len { *out.add(i) = *a.add(i) / *b.add(i); i += 1; }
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
            for ox in 0..out_w {
                let mut best = -3.4e38f32;
                for ky in 0..kh {
                    let iy_s = (oy * sh + ky) as isize - pt as isize;
                    if iy_s < 0 || iy_s >= in_h as isize {
                        continue;
                    }
                    let i_row = i_bc.add((iy_s as usize) * in_w);
                    for kx in 0..kw {
                        let ix_s = (ox * sw + kx) as isize - pl as isize;
                        if ix_s >= 0 && ix_s < in_w as isize {
                            let v = *i_row.add(ix_s as usize);
                            if v > best {
                                best = v;
                            }
                        }
                    }
                }
                *o_row.add(ox) = best;
            }
        }
    }
}
