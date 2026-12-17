// Neutral charge equilibration (one invocation, loops over atoms):
//   qu_n = out[n, 0] (+ previous q_n),  f_n = out[n, 1]^2,  F = sum f + 1e-6,  dQ = Q - sum qu
//   q_n = qu_n + f_n / F * dQ
struct Params {
  n: u32,
  outOff: u32, // MLP output rows [q, f, ...]
  outStride: u32,
  prevOff: u32, // previous charges (only read when hasPrev == 1)
  prevStride: u32,
  hasPrev: u32,
  qOff: u32, // where the new charges go (charge column of the next pass input)
  qStride: u32,
  scOff: u32, // receives F and dQ for the reverse pass
  chargeOff: u32, // total molecular charge Q
  resOff: u32, // result block copy of the charges (only written when hasRes == 1)
  hasRes: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

fn unnormalized(n: u32) -> f32 {
  var qu = A[U.outOff + n * U.outStride];
  if (U.hasPrev == 1u) {
    qu += A[U.prevOff + n * U.prevStride];
  }
  return qu;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
  var fsum = 0.0;
  var qsum = 0.0;
  for (var n = 0u; n < U.n; n++) {
    let fr = A[U.outOff + n * U.outStride + 1u];
    fsum += fr * fr;
    qsum += unnormalized(n);
  }
  let F = fsum + 1e-6;
  let dQ = A[U.chargeOff] - qsum;
  A[U.scOff] = F;
  A[U.scOff + 1u] = dQ;
  for (var n = 0u; n < U.n; n++) {
    let fr = A[U.outOff + n * U.outStride + 1u];
    let q = unnormalized(n) + (fr * fr / F) * dQ;
    A[U.qOff + n * U.qStride] = q;
    if (U.hasRes == 1u) {
      A[U.resOff + n] = q;
    }
  }
}
