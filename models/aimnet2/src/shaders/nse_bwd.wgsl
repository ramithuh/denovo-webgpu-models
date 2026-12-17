// Reverse of the charge equilibration q_n = qu_n + f_n / F * dQ (f = fr^2):
//   s = sum_m gq_m f_m / F,   dE/d qu_n = gq_n - s,   dE/d fr_n = 2 fr_n (gq_n - s) dQ / F
// Written into columns 0 and 1 of the pre-activation gradient of the MLP output
// (optionally times GELU'), and dE/d qu is kept as the carry for the pass below.
struct Params {
  n: u32,
  gqOff: u32,
  outOff: u32, // MLP output rows [q, f, ...] of this pass
  outStride: u32,
  scOff: u32, // F, dQ from the forward pass
  gquOff: u32,
  gzOff: u32, // same stride as the output
  zOff: u32, // pre-activations of the output (only read when act == 1)
  act: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  if (n >= U.n) {
    return;
  }
  let F = A[U.scOff];
  let dQ = A[U.scOff + 1u];
  var s = 0.0;
  for (var m = 0u; m < U.n; m++) {
    let fr = A[U.outOff + m * U.outStride + 1u];
    s += A[U.gqOff + m] * fr * fr;
  }
  s /= F;
  let frn = A[U.outOff + n * U.outStride + 1u];
  var gqu = A[U.gqOff + n] - s;
  var gfr = 2.0 * frn * (gqu * dQ) / F;
  A[U.gquOff + n] = gqu;
  let o = n * U.outStride;
  if (U.act == 1u) {
    gqu *= dgelu(A[U.zOff + o]);
    gfr *= dgelu(A[U.zOff + o + 1u]);
  }
  A[U.gzOff + o] = gqu;
  A[U.gzOff + o + 1u] = gfr;
}
