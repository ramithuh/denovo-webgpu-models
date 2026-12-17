// Long-range Coulomb per atom: w_i = sum_{j != i} (1 - fexp(d_ij)) / d_ij * q_j, with the
// short-range part switched off by fexp(d) = exp(1 - 1 / (1 - xr^2)), xr = min(d / rc, 1 - 1e-6).
// Writes w_i (needed by the reverse pass) and w_i * q_i; the CPU multiplies the sum by KC.
struct Params {
  n: u32,
  qOff: u32,
  qStride: u32,
  rcOff: u32, // W: outputs.srcoulomb.rc
  wqOff: u32,
  resOff: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= U.n) {
    return;
  }
  let rc = W[U.rcOff];
  var wq = 0.0;
  for (var j = 0u; j < U.n; j++) {
    if (j == i) {
      continue;
    }
    let d = P[(i * U.n + j) * PAIR_STRIDE + 3u];
    let xr = min(d / rc, 0.999999);
    let fexp = exp(1.0 - 1.0 / (1.0 - xr * xr));
    wq += (1.0 - fexp) / d * A[U.qOff + j * U.qStride];
  }
  A[U.wqOff + i] = wq;
  A[U.resOff + i] = wq * A[U.qOff + i * U.qStride];
}
