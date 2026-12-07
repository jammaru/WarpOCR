import { WGSL_ACTIVATION_HELPERS } from './common.ts';

export const CONV2D_GENERAL_WGSL = /* wgsl */ `
${WGSL_ACTIVATION_HELPERS}

struct ConvParams {
  in_c: u32,
  in_h: u32,
  in_w: u32,
  out_c: u32,
  out_h: u32,
  out_w: u32,
  k_h: u32,
  k_w: u32,
  s_h: u32,
  s_w: u32,
  p_t: u32,
  p_l: u32,
  d_h: u32,
  d_w: u32,
  group: u32,
  has_bias: u32,
  act_kind: u32,
  alpha: f32,
  beta: f32,
  _pad: u32,
}

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weight_buf: array<f32>;
@group(0) @binding(2) var<storage, read> bias_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: ConvParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let oc = gid.z;
  if (ox >= p.out_w || oy >= p.out_h || oc >= p.out_c) {
    return;
  }

  let ic_per_group = p.in_c / p.group;
  let oc_per_group = p.out_c / p.group;
  let g = oc / oc_per_group;
  let ic_start = g * ic_per_group;

  var sum: f32 = select(0.0, bias_buf[oc], p.has_bias != 0u);
  let w_oc_base = oc * ic_per_group * p.k_h * p.k_w;
  let in_hw = p.in_h * p.in_w;

  for (var ic: u32 = 0u; ic < ic_per_group; ic = ic + 1u) {
    let in_c_base = (ic_start + ic) * in_hw;
    let w_ic_base = w_oc_base + ic * p.k_h * p.k_w;
    for (var ky: u32 = 0u; ky < p.k_h; ky = ky + 1u) {
      let iy_i = i32(oy * p.s_h + ky * p.d_h) - i32(p.p_t);
      if (iy_i < 0 || iy_i >= i32(p.in_h)) {
        continue;
      }
      let in_row = in_c_base + u32(iy_i) * p.in_w;
      let w_row = w_ic_base + ky * p.k_w;
      for (var kx: u32 = 0u; kx < p.k_w; kx = kx + 1u) {
        let ix_i = i32(ox * p.s_w + kx * p.d_w) - i32(p.p_l);
        if (ix_i >= 0 && ix_i < i32(p.in_w)) {
          sum = fma(input_buf[in_row + u32(ix_i)], weight_buf[w_row + kx], sum);
        }
      }
    }
  }

  let out_idx = (oc * p.out_h + oy) * p.out_w + ox;
  output_buf[out_idx] = apply_act(sum, p.act_kind, p.alpha, p.beta);
}
`;

export const CONV2D_1X1_WGSL = /* wgsl */ `
${WGSL_ACTIVATION_HELPERS}

struct Conv1x1Params {
  in_c: u32,
  out_c: u32,
  spatial: u32,
  has_bias: u32,
  act_kind: u32,
  alpha: f32,
  beta: f32,
  _pad: u32,
}

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weight_buf: array<f32>;
@group(0) @binding(2) var<storage, read> bias_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Conv1x1Params;

var<workgroup> tile_w: array<f32, 256>;   // 16 oc x 16 ic
var<workgroup> tile_x: array<f32, 1024>;  // 16 ic x 64 spatial

// 16x16 shared-memory tiled Conv1x1 GEMM: each thread computes 1 oc x 4 spatial elements
@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tx = lid.x; // 0..15 -> 4 spatial elems each (64 per workgroup)
  let ty = lid.y; // 0..15 -> 1 oc each (16 per workgroup)
  let oc = wid.y * 16u + ty;
  let s_base = wid.x * 64u;
  let s0 = s_base + tx * 4u;

  let b_val = select(0.0, bias_buf[min(oc, p.out_c - 1u)], p.has_bias != 0u && oc < p.out_c);
  var a0 = b_val;
  var a1 = b_val;
  var a2 = b_val;
  var a3 = b_val;

  let w_oc_base = oc * p.in_c;
  for (var ic_base: u32 = 0u; ic_base < p.in_c; ic_base = ic_base + 16u) {
    let w_ic = ic_base + tx;
    tile_w[ty * 16u + tx] = select(0.0, weight_buf[w_oc_base + w_ic], oc < p.out_c && w_ic < p.in_c);

    let x_ic = ic_base + ty;
    let x_row = x_ic * p.spatial;
    let valid_ic = x_ic < p.in_c;
    let t_row = ty * 64u + tx * 4u;
    tile_x[t_row]      = select(0.0, input_buf[x_row + min(s0,      p.spatial - 1u)], valid_ic && s0      < p.spatial);
    tile_x[t_row + 1u] = select(0.0, input_buf[x_row + min(s0 + 1u, p.spatial - 1u)], valid_ic && s0 + 1u < p.spatial);
    tile_x[t_row + 2u] = select(0.0, input_buf[x_row + min(s0 + 2u, p.spatial - 1u)], valid_ic && s0 + 2u < p.spatial);
    tile_x[t_row + 3u] = select(0.0, input_buf[x_row + min(s0 + 3u, p.spatial - 1u)], valid_ic && s0 + 3u < p.spatial);

    workgroupBarrier();

    let w_row = ty * 16u;
    let x_col = tx * 4u;
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      let w = tile_w[w_row + k];
      let x_idx = k * 64u + x_col;
      a0 = fma(tile_x[x_idx],      w, a0);
      a1 = fma(tile_x[x_idx + 1u], w, a1);
      a2 = fma(tile_x[x_idx + 2u], w, a2);
      a3 = fma(tile_x[x_idx + 3u], w, a3);
    }

    workgroupBarrier();
  }

  if (oc >= p.out_c) {
    return;
  }
  let out_base = oc * p.spatial;
  if (s0      < p.spatial) { output_buf[out_base + s0]      = apply_act(a0, p.act_kind, p.alpha, p.beta); }
  if (s0 + 1u < p.spatial) { output_buf[out_base + s0 + 1u] = apply_act(a1, p.act_kind, p.alpha, p.beta); }
  if (s0 + 2u < p.spatial) { output_buf[out_base + s0 + 2u] = apply_act(a2, p.act_kind, p.alpha, p.beta); }
  if (s0 + 3u < p.spatial) { output_buf[out_base + s0 + 3u] = apply_act(a3, p.act_kind, p.alpha, p.beta); }
}
`;

export const CONV_TRANSPOSE2D_WGSL = /* wgsl */ `
${WGSL_ACTIVATION_HELPERS}

struct ConvTParams {
  in_c: u32,
  in_h: u32,
  in_w: u32,
  out_c: u32,
  out_h: u32,
  out_w: u32,
  k_h: u32,
  k_w: u32,
  s_h: u32,
  s_w: u32,
  p_t: u32,
  p_l: u32,
  has_bias: u32,
  act_kind: u32,
  alpha: f32,
  beta: f32,
}

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weight_buf: array<f32>;
@group(0) @binding(2) var<storage, read> bias_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: ConvTParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let oc = gid.z;
  if (ox >= p.out_w || oy >= p.out_h || oc >= p.out_c) {
    return;
  }

  var sum: f32 = select(0.0, bias_buf[oc], p.has_bias != 0u);
  let in_hw = p.in_h * p.in_w;
  let w_oc_stride = p.k_h * p.k_w;
  let w_ic_stride = p.out_c * w_oc_stride;

  for (var ky: u32 = 0u; ky < p.k_h; ky = ky + 1u) {
    let num_y = i32(oy + p.p_t) - i32(ky);
    if (num_y < 0 || (u32(num_y) % p.s_h) != 0u) {
      continue;
    }
    let iy = u32(num_y) / p.s_h;
    if (iy >= p.in_h) {
      continue;
    }
    for (var kx: u32 = 0u; kx < p.k_w; kx = kx + 1u) {
      let num_x = i32(ox + p.p_l) - i32(kx);
      if (num_x < 0 || (u32(num_x) % p.s_w) != 0u) {
        continue;
      }
      let ix = u32(num_x) / p.s_w;
      if (ix >= p.in_w) {
        continue;
      }
      let in_xy = iy * p.in_w + ix;
      let w_k = oc * w_oc_stride + ky * p.k_w + kx;
      for (var ic: u32 = 0u; ic < p.in_c; ic = ic + 1u) {
        sum = fma(input_buf[ic * in_hw + in_xy], weight_buf[ic * w_ic_stride + w_k], sum);
      }
    }
  }

  let out_idx = (oc * p.out_h + oy) * p.out_w + ox;
  output_buf[out_idx] = apply_act(sum, p.act_kind, p.alpha, p.beta);
}
`;
