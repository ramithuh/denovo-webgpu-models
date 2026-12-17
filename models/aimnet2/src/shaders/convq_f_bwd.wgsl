// Reverse of the charge convolution with respect to the charges, plus the direct paths:
//   gq[j] = carry_j + gin[j, charge column] + sum_i sum_g gs_ij[g] * (dT_i[g, 0] + dT_i[g, 1..3] . u_ij)
// The carry is either the Coulomb term 2 KC w_j (last pass) or dE/d(qu) of the pass above.
struct Params {
  n: u32,
  tOff: u32, // dT of the charge convolution (16 channels)
  ginOff: u32,
  ginStride: u32,
  qCol: u32,
  carryOff: u32,
  coulomb: u32, // 1: carry is w_j and gets multiplied by 2 KC
  gqOff: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= U.n) {
    return;
  }
  var s = 0.0;
  for (var i = 0u; i < U.n; i++) {
    let base = (j * U.n + i) * PAIR_STRIDE;
    let d = P[base + 3u];
    if (d == 0.0) {
      continue;
    }
    let u = vec3<f32>(P[base], P[base + 1u], P[base + 2u]);
    for (var g = 0u; g < NG; g++) {
      let t = U.tOff + (i * NG + g) * 4u;
      s += P[base + 4u + g] * (A[t] - dot(vec3<f32>(A[t + 1u], A[t + 2u], A[t + 3u]), u));
    }
  }
  var carry = A[U.carryOff + j];
  if (U.coulomb == 1u) {
    carry *= 2.0 * KC;
  }
  A[U.gqOff + j] = s + A[U.ginOff + j * U.ginStride + U.qCol] + carry;
}
