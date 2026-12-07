import { WGSL_ACTIVATION_HELPERS } from './common.ts';

export const CONV2D_BATCH_GENERAL_WGSL = /* wgsl */ `
${WGSL_ACTIVATION_HELPERS}

struct ConvParams {
  batch: u32,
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
  let boc = gid.z;
  let b = boc / p.out_c;
  let oc = boc - b * p.out_c;
  if (ox >= p.out_w || oy >= p.out_h || b >= p.batch) {
    return;
  }

  let ic_per_group = p.in_c / p.group;
  let oc_per_group = p.out_c / p.group;
  let g = oc / oc_per_group;
  let ic_start = g * ic_per_group;

  var sum: f32 = select(0.0, bias_buf[oc], p.has_bias != 0u);
  let w_oc_base = oc * ic_per_group * p.k_h * p.k_w;
  let in_hw = p.in_h * p.in_w;
  let in_b_base = b * p.in_c * in_hw;

  for (var ic: u32 = 0u; ic < ic_per_group; ic = ic + 1u) {
    let in_c_base = in_b_base + (ic_start + ic) * in_hw;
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

  let out_idx = ((b * p.out_c + oc) * p.out_h + oy) * p.out_w + ox;
  output_buf[out_idx] = apply_act(sum, p.act_kind, p.alpha, p.beta);
}
`;

export const CONV2D_BATCH_1X1_WGSL = /* wgsl */ `
${WGSL_ACTIVATION_HELPERS}

struct Conv1x1Params {
  batch: u32,
  in_c: u32,
  out_c: u32,
  spatial: u32,
  has_bias: u32,
  act_kind: u32,
  alpha: f32,
  beta: f32,
}

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weight_buf: array<f32>;
@group(0) @binding(2) var<storage, read> bias_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Conv1x1Params;

var<workgroup> tile_w: array<f32, 256>;   // 16 oc x 16 ic
var<workgroup> tile_x: array<f32, 1024>;  // 16 ic x 64 spatial

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tx = lid.x; // 0..15 (each computes 4 spatial elements -> 64 total)
  let ty = lid.y; // 0..15 (output channel)
  let oc = wid.y * 16u + ty;
  let s_base = wid.x * 64u + tx * 4u;
  let b = wid.z;
  if (b >= p.batch) {
    return;
  }

  let valid_oc = oc < p.out_c;
  let bias = select(0.0, bias_buf[min(oc, p.out_c - 1u)], p.has_bias != 0u && valid_oc);
  var a0 = bias;
  var a1 = bias;
  var a2 = bias;
  var a3 = bias;

  let w_oc_base = oc * p.in_c;
  let in_b_base = b * p.in_c * p.spatial;

  var k_tile: u32 = 0u;
  while (k_tile < p.in_c) {
    // Load 16x16 weight tile: row = ty (oc), col = tx (ic)
    let w_ic = k_tile + tx;
    tile_w[ty * 16u + tx] = select(
      0.0,
      weight_buf[w_oc_base + w_ic],
      valid_oc && w_ic < p.in_c,
    );

    // Load 16x64 input tile: row = ty (ic), col = tx*4 + 0..3 (spatial)
    let x_ic = k_tile + ty;
    let x_row_valid = x_ic < p.in_c;
    let in_row = in_b_base + x_ic * p.spatial;
    let x_tile_row = ty * 64u + tx * 4u;
    tile_x[x_tile_row + 0u] = select(0.0, input_buf[in_row + s_base + 0u], x_row_valid && (s_base + 0u) < p.spatial);
    tile_x[x_tile_row + 1u] = select(0.0, input_buf[in_row + s_base + 1u], x_row_valid && (s_base + 1u) < p.spatial);
    tile_x[x_tile_row + 2u] = select(0.0, input_buf[in_row + s_base + 2u], x_row_valid && (s_base + 2u) < p.spatial);
    tile_x[x_tile_row + 3u] = select(0.0, input_buf[in_row + s_base + 3u], x_row_valid && (s_base + 3u) < p.spatial);

    workgroupBarrier();

    let w_row = ty * 16u;
    let x_col = tx * 4u;
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      let wv = tile_w[w_row + k];
      let xb = k * 64u + x_col;
      a0 = fma(tile_x[xb + 0u], wv, a0);
      a1 = fma(tile_x[xb + 1u], wv, a1);
      a2 = fma(tile_x[xb + 2u], wv, a2);
      a3 = fma(tile_x[xb + 3u], wv, a3);
    }

    workgroupBarrier();
    k_tile = k_tile + 16u;
  }

  if (!valid_oc) {
    return;
  }
  let out_base = (b * p.out_c + oc) * p.spatial;
  if (s_base + 0u < p.spatial) { output_buf[out_base + s_base + 0u] = apply_act(a0, p.act_kind, p.alpha, p.beta); }
  if (s_base + 1u < p.spatial) { output_buf[out_base + s_base + 1u] = apply_act(a1, p.act_kind, p.alpha, p.beta); }
  if (s_base + 2u < p.spatial) { output_buf[out_base + s_base + 2u] = apply_act(a2, p.act_kind, p.alpha, p.beta); }
  if (s_base + 3u < p.spatial) { output_buf[out_base + s_base + 3u] = apply_act(a3, p.act_kind, p.alpha, p.beta); }
}
`;

export const POOL2D_BATCH_WGSL = /* wgsl */ `
struct PoolParams {
  is_avg: u32,
  batch_c: u32,
  in_h: u32,
  in_w: u32,
  out_h: u32,
  out_w: u32,
  k_h: u32,
  k_w: u32,
  s_h: u32,
  s_w: u32,
  p_t: u32,
  p_l: u32,
}

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: PoolParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let bc = gid.z;
  if (ox >= p.out_w || oy >= p.out_h || bc >= p.batch_c) { return; }

  let in_base = bc * p.in_h * p.in_w;
  if (p.is_avg != 0u) {
    var sum: f32 = 0.0;
    var count: f32 = 0.0;
    for (var ky: u32 = 0u; ky < p.k_h; ky = ky + 1u) {
      let iy = i32(oy * p.s_h + ky) - i32(p.p_t);
      if (iy < 0 || iy >= i32(p.in_h)) { continue; }
      for (var kx: u32 = 0u; kx < p.k_w; kx = kx + 1u) {
        let ix = i32(ox * p.s_w + kx) - i32(p.p_l);
        if (ix >= 0 && ix < i32(p.in_w)) {
          sum = sum + input_buf[in_base + u32(iy) * p.in_w + u32(ix)];
          count = count + 1.0;
        }
      }
    }
    output_buf[(bc * p.out_h + oy) * p.out_w + ox] = sum / max(count, 1.0);
  } else {
    var best: f32 = -3.4028234663852886e+38;
    for (var ky: u32 = 0u; ky < p.k_h; ky = ky + 1u) {
      let iy = i32(oy * p.s_h + ky) - i32(p.p_t);
      if (iy < 0 || iy >= i32(p.in_h)) { continue; }
      for (var kx: u32 = 0u; kx < p.k_w; kx = kx + 1u) {
        let ix = i32(ox * p.s_w + kx) - i32(p.p_l);
        if (ix >= 0 && ix < i32(p.in_w)) {
          best = max(best, input_buf[in_base + u32(iy) * p.in_w + u32(ix)]);
        }
      }
    }
    output_buf[(bc * p.out_h + oy) * p.out_w + ox] = best;
  }
}
`;

export const CONCAT_AXIS1_BATCH_WGSL = /* wgsl */ `
struct ConcatBatchParams {
  batch: u32,
  src_c: u32,
  dst_c: u32,
  dst_c_offset: u32,
  spatial: u32,
  total: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<storage, read> src_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: ConcatBatchParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.total) { return; }
  let per_b = p.src_c * p.spatial;
  let b = idx / per_b;
  let rem = idx - b * per_b;
  let c = rem / p.spatial;
  let s = rem - c * p.spatial;
  let dst_idx = (b * p.dst_c + (p.dst_c_offset + c)) * p.spatial + s;
  dst_buf[dst_idx] = src_buf[idx];
}
`;

export const BINARY_4D_WGSL = /* wgsl */ `
struct Binary4DParams {
  op_kind: u32, // 0=add, 1=mul, 2=div, 3=sub
  total: u32,
  o0: u32,
  o1: u32,
  o2: u32,
  o3: u32,
  a0: u32,
  a1: u32,
  a2: u32,
  a3: u32,
  b0: u32,
  b1: u32,
  b2: u32,
  b3: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<storage, read> a_buf: array<f32>;
@group(0) @binding(1) var<storage, read> b_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: Binary4DParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.total) { return; }

  let d3 = idx % p.o3;
  var t = idx / p.o3;
  let d2 = t % p.o2;
  t = t / p.o2;
  let d1 = t % p.o1;
  let d0 = t / p.o1;

  let ia0 = select(0u, d0, p.a0 > 1u);
  let ia1 = select(0u, d1, p.a1 > 1u);
  let ia2 = select(0u, d2, p.a2 > 1u);
  let ia3 = select(0u, d3, p.a3 > 1u);
  let va = a_buf[((ia0 * p.a1 + ia1) * p.a2 + ia2) * p.a3 + ia3];

  let ib0 = select(0u, d0, p.b0 > 1u);
  let ib1 = select(0u, d1, p.b1 > 1u);
  let ib2 = select(0u, d2, p.b2 > 1u);
  let ib3 = select(0u, d3, p.b3 > 1u);
  let vb = b_buf[((ib0 * p.b1 + ib1) * p.b2 + ib2) * p.b3 + ib3];

  var res: f32 = va + vb;
  if (p.op_kind == 1u) {
    res = va * vb;
  } else if (p.op_kind == 2u) {
    res = va / vb;
  } else if (p.op_kind == 3u) {
    res = va - vb;
  }
  out_buf[idx] = res;
}
`;

export const TRANSPOSE_5D_WGSL = /* wgsl */ `
struct Transpose5DParams {
  total: u32,
  rank: u32,
  _p0: u32,
  _p1: u32,
  out_dims: vec4<u32>,
  out_dim4: u32,
  in_strides0: u32,
  in_strides1: u32,
  in_strides2: u32,
  in_strides3: u32,
  in_strides4: u32,
  _p2: u32,
  _p3: u32,
}

@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: Transpose5DParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.total) { return; }

  var rem = idx;
  let c4 = rem % p.out_dim4;
  rem = rem / p.out_dim4;
  let c3 = rem % p.out_dims.w;
  rem = rem / p.out_dims.w;
  let c2 = rem % p.out_dims.z;
  rem = rem / p.out_dims.z;
  let c1 = rem % p.out_dims.y;
  let c0 = rem / p.out_dims.y;

  let src_idx = c0 * p.in_strides0 + c1 * p.in_strides1 + c2 * p.in_strides2 + c3 * p.in_strides3 + c4 * p.in_strides4;
  out_buf[idx] = in_buf[src_idx];
}
`;

export const SLICE_AXIS0_WGSL = /* wgsl */ `
struct SliceParams {
  count: u32,
  src_offset: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<storage, read> src_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: SliceParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.count) { return; }
  dst_buf[i] = src_buf[p.src_offset + i];
}
`;

export const LAYERNORM_WGSL = /* wgsl */ `
struct LnParams {
  rows: u32,
  cols: u32,
  eps: f32,
  _pad: u32,
}

@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
@group(0) @binding(1) var<storage, read> gamma_buf: array<f32>;
@group(0) @binding(2) var<storage, read> beta_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: LnParams;

var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.cols;

  var sum: f32 = 0.0;
  var c = tid;
  while (c < p.cols) {
    sum = sum + in_buf[base + c];
    c = c + 128u;
  }
  smem[tid] = sum;
  workgroupBarrier();
  var stride: u32 = 64u;
  while (stride > 0u) {
    if (tid < stride) { smem[tid] = smem[tid] + smem[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let mean = smem[0] / f32(p.cols);
  workgroupBarrier();

  var var_sum: f32 = 0.0;
  c = tid;
  while (c < p.cols) {
    let d = in_buf[base + c] - mean;
    var_sum = var_sum + d * d;
    c = c + 128u;
  }
  smem[tid] = var_sum;
  workgroupBarrier();
  stride = 64u;
  while (stride > 0u) {
    if (tid < stride) { smem[tid] = smem[tid] + smem[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv_std = inverseSqrt(smem[0] / f32(p.cols) + p.eps);

  c = tid;
  while (c < p.cols) {
    let norm = (in_buf[base + c] - mean) * inv_std;
    out_buf[base + c] = norm * gamma_buf[c] + beta_buf[c];
    c = c + 128u;
  }
}
`;

export const MATMUL_BATCH_WGSL = /* wgsl */ `
struct MatMulParams {
  batch: u32,
  b_has_batch: u32,
  m: u32,
  n: u32,
  k: u32,
  has_bias: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<storage, read> a_buf: array<f32>;
@group(0) @binding(1) var<storage, read> b_buf: array<f32>;
@group(0) @binding(2) var<storage, read> bias_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: MatMulParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x;
  let row = gid.y;
  let b = gid.z;
  if (col >= p.n || row >= p.m || b >= p.batch) { return; }

  let a_base = (b * p.m + row) * p.k;
  let b_base = select(0u, b * p.k * p.n, p.b_has_batch != 0u);
  var sum: f32 = select(0.0, bias_buf[col], p.has_bias != 0u);
  for (var i: u32 = 0u; i < p.k; i = i + 1u) {
    sum = fma(a_buf[a_base + i], b_buf[b_base + i * p.n + col], sum);
  }
  out_buf[(b * p.m + row) * p.n + col] = sum;
}
`;

export const SOFTMAX_LAST_WGSL = /* wgsl */ `
struct SoftmaxParams {
  rows: u32,
  cols: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: SoftmaxParams;

var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.cols;

  var local_max: f32 = -3.4028234663852886e+38;
  var c = tid;
  while (c < p.cols) {
    local_max = max(local_max, in_buf[base + c]);
    c = c + 128u;
  }
  smem[tid] = local_max;
  workgroupBarrier();
  var stride: u32 = 64u;
  while (stride > 0u) {
    if (tid < stride) { smem[tid] = max(smem[tid], smem[tid + stride]); }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let row_max = smem[0];
  workgroupBarrier();

  var local_sum: f32 = 0.0;
  c = tid;
  while (c < p.cols) {
    local_sum = local_sum + exp(in_buf[base + c] - row_max);
    c = c + 128u;
  }
  smem[tid] = local_sum;
  workgroupBarrier();
  stride = 64u;
  while (stride > 0u) {
    if (tid < stride) { smem[tid] = smem[tid] + smem[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv_sum = 1.0 / smem[0];

  c = tid;
  while (c < p.cols) {
    out_buf[base + c] = exp(in_buf[base + c] - row_max) * inv_sum;
    c = c + 128u;
  }
}
`;

/**
 * Fused GPU Linear Projection + Online Log-Sum-Exp Softmax + CTC ArgMax!
 * Eliminates materializing [B, T, 18710] in VRAM and cuts GPU->CPU readback by ~9,355x!
 * Writes 2x 32-bit words per (b, t): [classId_bits_as_u32, prob_bits_as_u32].
 */
export const FUSED_CTC_ARGMAX_WGSL = /* wgsl */ `
struct CtcParams {
  rows: u32,        // B * T
  hidden: u32,      // 120
  num_classes: u32, // 18710
  _pad: u32,
}

@group(0) @binding(0) var<storage, read> feat_buf: array<f32>;    // [rows, hidden]
@group(0) @binding(1) var<storage, read> weight_buf: array<f32>;  // [hidden, num_classes]
@group(0) @binding(2) var<storage, read> bias_buf: array<f32>;    // [num_classes]
@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>; // [rows * 2]: (classId, bitcast<u32>(prob))
@group(0) @binding(4) var<uniform> p: CtcParams;

var<workgroup> shared_feat: array<f32, 256>;
var<workgroup> smem_max: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;
var<workgroup> smem_sum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;

  // Cooperatively cache feature vector [hidden] in fast workgroup memory
  if (tid < p.hidden) {
    shared_feat[tid] = feat_buf[row * p.hidden + tid];
  }
  workgroupBarrier();

  // Online numerically stable max + sum-exp across all 18,710 classes!
  var best_val: f32 = -3.4028234663852886e+38;
  var best_cls: u32 = 0u;
  var sum_exp: f32 = 0.0;

  var cls = tid;
  while (cls < p.num_classes) {
    var acc0: f32 = bias_buf[cls];
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var k: u32 = 0u;
    let k_end = p.hidden & (~3u);
    while (k < k_end) {
      let base_w = k * p.num_classes + cls;
      acc0 = fma(shared_feat[k], weight_buf[base_w], acc0);
      acc1 = fma(shared_feat[k + 1u], weight_buf[base_w + p.num_classes], acc1);
      acc2 = fma(shared_feat[k + 2u], weight_buf[base_w + p.num_classes * 2u], acc2);
      acc3 = fma(shared_feat[k + 3u], weight_buf[base_w + p.num_classes * 3u], acc3);
      k = k + 4u;
    }
    var acc = (acc0 + acc1) + (acc2 + acc3);
    while (k < p.hidden) {
      acc = fma(shared_feat[k], weight_buf[k * p.num_classes + cls], acc);
      k = k + 1u;
    }
    if (acc > best_val) {
      sum_exp = sum_exp * exp(best_val - acc) + 1.0;
      best_val = acc;
      best_cls = cls;
    } else {
      sum_exp = sum_exp + exp(acc - best_val);
    }
    cls = cls + 256u;
  }

  smem_max[tid] = best_val;
  smem_idx[tid] = best_cls;
  smem_sum[tid] = sum_exp;
  workgroupBarrier();

  var stride: u32 = 128u;
  while (stride > 0u) {
    if (tid < stride) {
      let m0 = smem_max[tid];
      let m1 = smem_max[tid + stride];
      let s0 = smem_sum[tid];
      let s1 = smem_sum[tid + stride];
      if (m1 > m0) {
        smem_sum[tid] = s0 * exp(m0 - m1) + s1;
        smem_max[tid] = m1;
        smem_idx[tid] = smem_idx[tid + stride];
      } else {
        smem_sum[tid] = s0 + s1 * exp(m1 - m0);
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid == 0u) {
    let prob = 1.0 / smem_sum[0];
    out_buf[row * 2u] = smem_idx[0];
    out_buf[row * 2u + 1u] = bitcast<u32>(prob);
  }
}
`;

/**
 * Zero-Copy GPU Perspective Warp + Vertical Auto-Rotation + Width-Bucketed Batch Pack!
 * Reads directly from resident original GPUTexture and writes [B, 3, 48, W_bucket] normalized
 * with PP-OCRv6 rec normalization (pixel - 0.5) / 0.5 in ONE compute dispatch!
 */
export const WARP_PACK_WGSL = /* wgsl */ `
struct WarpQuad {
  // Quad corners in normalized UV [0..1] after vertical orientation ordering:
  // p0=top-left, p1=top-right, p2=bottom-right, p3=bottom-left
  p0x: f32, p0y: f32,
  p1x: f32, p1y: f32,
  p2x: f32, p2y: f32,
  p3x: f32, p3y: f32,
  valid_w: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

struct WarpParams {
  batch: u32,
  out_h: u32,
  out_w: u32,
  _pad: u32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<storage, read> quads: array<WarpQuad>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: WarpParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let b = gid.z;
  if (x >= p.out_w || y >= p.out_h || b >= p.batch) { return; }

  let q = quads[b];
  let hw = p.out_h * p.out_w;
  let b_base = b * 3u * hw;
  let xy = y * p.out_w + x;

  if (x >= q.valid_w) {
    // Zero-pad right side in normalized space (0.0 matches PP-OCRv6 pad)
    out_buf[b_base + xy] = 0.0;
    out_buf[b_base + hw + xy] = 0.0;
    out_buf[b_base + 2u * hw + xy] = 0.0;
    return;
  }

  let u = (f32(x) + 0.5) / f32(q.valid_w);
  let v = (f32(y) + 0.5) / f32(p.out_h);

  // Bilinear quad interpolation across the 4 corners
  let top_x = mix(q.p0x, q.p1x, u);
  let top_y = mix(q.p0y, q.p1y, u);
  let bot_x = mix(q.p3x, q.p2x, u);
  let bot_y = mix(q.p3y, q.p2y, u);
  let uv = vec2<f32>(mix(top_x, bot_x, v), mix(top_y, bot_y, v));

  let rgba = textureSampleLevel(src_tex, src_sampler, uv, 0.0);
  // PP-OCRv6 rec normalization: (val - 0.5) / 0.5 = val * 2.0 - 1.0 (RGB order)
  out_buf[b_base + xy] = rgba.r * 2.0 - 1.0;
  out_buf[b_base + hw + xy] = rgba.g * 2.0 - 1.0;
  out_buf[b_base + 2u * hw + xy] = rgba.b * 2.0 - 1.0;
}
`;
