// Pair geometry and radial AEV for every ordered pair (i, j):
//   gs_ij[g] = exp(-eta (d - shift_g)^2) * (0.5 cos(pi d / rc) + 0.5)   for d < rc, else 0.
struct Params {
  n: u32,
  xOff: u32, // coordinates, 3 per atom
  rcOff: u32, // W: aev.rc_s
  etaOff: u32, // W: aev.eta_s
  shiftsOff: u32, // W: aev.shifts_s (16)
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i >= U.n || j >= U.n) {
    return;
  }
  let base = (i * U.n + j) * PAIR_STRIDE;
  if (i == j) {
    for (var k = 0u; k < 20u; k++) {
      P[base + k] = 0.0;
    }
    return;
  }
  let xi = vec3<f32>(A[U.xOff + 3u * i], A[U.xOff + 3u * i + 1u], A[U.xOff + 3u * i + 2u]);
  let xj = vec3<f32>(A[U.xOff + 3u * j], A[U.xOff + 3u * j + 1u], A[U.xOff + 3u * j + 2u]);
  let r = xj - xi;
  let d = sqrt(dot(r, r));
  let u = r / d;
  P[base] = u.x;
  P[base + 1u] = u.y;
  P[base + 2u] = u.z;
  P[base + 3u] = d;
  let rc = W[U.rcOff];
  let eta = W[U.etaOff];
  var fc = 0.0;
  if (d < rc) {
    fc = 0.5 * (cos(max(d, 1e-6) * (PI / rc)) + 1.0);
  }
  for (var g = 0u; g < NG; g++) {
    let t = d - W[U.shiftsOff + g];
    P[base + 4u + g] = exp(-eta * t * t) * fc;
  }
}
