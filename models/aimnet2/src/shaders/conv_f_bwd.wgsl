// Reverse of ConvSV step 1 with respect to the atomic features, plus the direct paths:
//   ga[j, c] = (carry) + gin[j, c] + sum_i gs_ij[g] * (dT_i[c, 0] + dT_i[c, 1..3] . u_ij)
// The pair table is read at (j, i), using gs_ji = gs_ij and u_ji = -u_ij. ga is the running
// dE/d(features) carried down the passes; it is also written (optionally times GELU') into the
// pre-activation gradient of the MLP that produced the feature update.
struct Params {
  n: u32,
  tOff: u32, // dT of the feature convolution (256 channels)
  ginOff: u32,
  ginStride: u32,
  gaOff: u32, // 256 per atom
  carry: u32, // 1: add the existing ga
  gzOff: u32, // output rows [q, f, delta a], stride gzStride
  gzStride: u32,
  zOff: u32, // pre-activations of that output, same stride (only read when act == 1)
  act: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let j = gid.y;
  if (c >= 256u || j >= U.n) {
    return;
  }
  let g = c % NG;
  var s = 0.0;
  for (var i = 0u; i < U.n; i++) {
    let base = (j * U.n + i) * PAIR_STRIDE;
    let g0 = P[base + 4u + g];
    if (g0 == 0.0) {
      continue;
    }
    let t = U.tOff + (i * 256u + c) * 4u;
    let u = vec3<f32>(P[base], P[base + 1u], P[base + 2u]);
    s += g0 * (A[t] - dot(vec3<f32>(A[t + 1u], A[t + 2u], A[t + 3u]), u));
  }
  var ga = s + A[U.ginOff + j * U.ginStride + c];
  if (U.carry == 1u) {
    ga += A[U.gaOff + j * 256u + c];
  }
  A[U.gaOff + j * 256u + c] = ga;
  let o = j * U.gzStride + 2u + c;
  if (U.act == 1u) {
    ga *= dgelu(A[U.zOff + o]);
  }
  A[U.gzOff + o] = ga;
}
