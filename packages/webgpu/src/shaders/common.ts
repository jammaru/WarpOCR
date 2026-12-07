export const ACT_NONE = 0;
export const ACT_RELU = 1;
export const ACT_SIGMOID = 2;
export const ACT_GELU = 3;
export const ACT_HARDSWISH = 4;

export const WGSL_ACTIVATION_HELPERS = /* wgsl */ `
fn erf_approx(x: f32) -> f32 {
  let s = select(-1.0, 1.0, x >= 0.0);
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
  return s * y;
}

fn apply_act(v: f32, act_kind: u32, alpha: f32, beta: f32) -> f32 {
  if (act_kind == 1u) {
    return max(v, 0.0);
  }
  if (act_kind == 2u) {
    return 1.0 / (1.0 + exp(-v));
  }
  if (act_kind == 3u) {
    return 0.5 * v * (1.0 + erf_approx(v * 0.7071067811865476));
  }
  if (act_kind == 4u) {
    let hs = clamp(alpha * v + beta, 0.0, 1.0);
    return v * hs;
  }
  return v;
}
`;
