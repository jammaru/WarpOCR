import { WGSL_ACTIVATION_HELPERS } from './common.ts';

export const MAX_POOL2D_WGSL = /* wgsl */ `
struct PoolParams {
  c: u32,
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
  _pad: u32,
}

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: PoolParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let ch = gid.z;
  if (ox >= p.out_w || oy >= p.out_h || ch >= p.c) {
    return;
  }

  var best: f32 = -3.4028234663852886e+38;
  let in_base = ch * p.in_h * p.in_w;
  for (var ky: u32 = 0u; ky < p.k_h; ky = ky + 1u) {
    let iy = i32(oy * p.s_h + ky) - i32(p.p_t);
    if (iy < 0 || iy >= i32(p.in_h)) { continue; }
    for (var kx: u32 = 0u; kx < p.k_w; kx = kx + 1u) {
      let ix = i32(ox * p.s_w + kx) - i32(p.p_l);
      if (ix >= 0 && ix < i32(p.in_w)) {
        let v = input_buf[in_base + u32(iy) * p.in_w + u32(ix)];
        best = max(best, v);
      }
    }
  }
  output_buf[(ch * p.out_h + oy) * p.out_w + ox] = best;
}
`;

export const GLOBAL_AVG_POOL_WGSL = /* wgsl */ `
struct GapParams {
  c: u32,
  spatial: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: GapParams;

var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let ch = wid.x;
  if (ch >= p.c) { return; }
  let tid = lid.x;
  let base = ch * p.spatial;

  var acc: f32 = 0.0;
  var idx = tid;
  while (idx < p.spatial) {
    acc = acc + input_buf[base + idx];
    idx = idx + 256u;
  }
  shared_sum[tid] = acc;
  workgroupBarrier();

  var stride: u32 = 128u;
  while (stride > 0u) {
    if (tid < stride) {
      shared_sum[tid] = shared_sum[tid] + shared_sum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid == 0u) {
    output_buf[ch] = shared_sum[0] / f32(p.spatial);
  }
}
`;

export const RESIZE_NEAREST_WGSL = /* wgsl */ `
struct ResizeParams {
  c: u32,
  in_h: u32,
  in_w: u32,
  out_h: u32,
  out_w: u32,
  scale_h: u32,
  scale_w: u32,
  _pad: u32,
}

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: ResizeParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  let ch = gid.z;
  if (ox >= p.out_w || oy >= p.out_h || ch >= p.c) { return; }
  let iy = min(oy / p.scale_h, p.in_h - 1u);
  let ix = min(ox / p.scale_w, p.in_w - 1u);
  output_buf[(ch * p.out_h + oy) * p.out_w + ox] = input_buf[(ch * p.in_h + iy) * p.in_w + ix];
}
`;

export const CONCAT_COPY_WGSL = /* wgsl */ `
struct ConcatParams {
  count: u32,
  dst_offset: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<storage, read> src_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: ConcatParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.count) { return; }
  dst_buf[p.dst_offset + i] = src_buf[i];
}
`;

export const BINARY_BROADCAST_WGSL = /* wgsl */ `
struct BinaryParams {
  op_kind: u32, // 0=add, 1=mul, 2=div
  total: u32,
  out_c: u32,
  out_h: u32,
  out_w: u32,
  a_c: u32,
  a_h: u32,
  a_w: u32,
  b_c: u32,
  b_h: u32,
  b_w: u32,
  _pad: u32,
}

@group(0) @binding(0) var<storage, read> a_buf: array<f32>;
@group(0) @binding(1) var<storage, read> b_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: BinaryParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.total) { return; }

  let hw = p.out_h * p.out_w;
  let c = idx / hw;
  let rem = idx - c * hw;
  let y = rem / p.out_w;
  let x = rem - y * p.out_w;

  let ac = select(0u, c, p.a_c > 1u);
  let ay = select(0u, y, p.a_h > 1u);
  let ax = select(0u, x, p.a_w > 1u);
  let va = a_buf[(ac * p.a_h + ay) * p.a_w + ax];

  let bc = select(0u, c, p.b_c > 1u);
  let by = select(0u, y, p.b_h > 1u);
  let bx = select(0u, x, p.b_w > 1u);
  let vb = b_buf[(bc * p.b_h + by) * p.b_w + bx];

  var res: f32 = va + vb;
  if (p.op_kind == 1u) {
    res = va * vb;
  } else if (p.op_kind == 2u) {
    res = va / vb;
  }
  out_buf[idx] = res;
}
`;

export const UNARY_WGSL = /* wgsl */ `
${WGSL_ACTIVATION_HELPERS}

struct UnaryParams {
  op_kind: u32, // 0=relu, 1=sigmoid, 2=erf, 3=gelu, 4=hardsigmoid, 5=hardswish
  total: u32,
  alpha: f32,
  beta: f32,
}

@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: UnaryParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.total) { return; }
  let v = in_buf[i];
  var res: f32 = v;
  if (p.op_kind == 0u) {
    res = max(v, 0.0);
  } else if (p.op_kind == 1u) {
    res = 1.0 / (1.0 + exp(-v));
  } else if (p.op_kind == 2u) {
    res = erf_approx(v);
  } else if (p.op_kind == 3u) {
    res = 0.5 * v * (1.0 + erf_approx(v * 0.7071067811865476));
  } else if (p.op_kind == 4u) {
    res = clamp(p.alpha * v + p.beta, 0.0, 1.0);
  } else if (p.op_kind == 5u) {
    res = v * clamp(p.alpha * v + p.beta, 0.0, 1.0);
  }
  out_buf[i] = res;
}
`;

export const PREPROCESS_DET_WGSL = /* wgsl */ `
struct PreDetParams {
  src_w: u32,
  src_h: u32,
  dst_w: u32,
  dst_h: u32,
  resized_w: u32,
  resized_h: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: PreDetParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  if (x >= p.dst_w || y >= p.dst_h) { return; }

  let hw = p.dst_h * p.dst_w;
  let idx = y * p.dst_w + x;

  if (x >= p.resized_w || y >= p.resized_h) {
    out_buf[idx] = -2.1179039301310043;          // (0 - 0.485) / 0.229
    out_buf[hw + idx] = -2.0357142857142856;     // (0 - 0.456) / 0.224
    out_buf[2u * hw + idx] = -1.8044444444444445;// (0 - 0.406) / 0.225
    return;
  }

  let u = (f32(x) + 0.5) / f32(p.resized_w);
  let v = (f32(y) + 0.5) / f32(p.resized_h);
  let rgba = textureSampleLevel(src_tex, src_sampler, vec2<f32>(u, v), 0.0);

  // ImageNet mean/std normalization (RGB order matching PP-OCRv6)
  out_buf[idx] = (rgba.r - 0.485) / 0.229;
  out_buf[hw + idx] = (rgba.g - 0.456) / 0.224;
  out_buf[2u * hw + idx] = (rgba.b - 0.406) / 0.225;
}
`;
