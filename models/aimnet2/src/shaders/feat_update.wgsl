// Residual feature update between passes: next[n, k] = cur[n, k] + out[n, 2 + k], k < 256.
struct Params {
  n: u32,
  srcOff: u32,
  srcStride: u32,
  deltaOff: u32, // MLP output rows [q, f, delta a (256)]
  deltaStride: u32,
  dstOff: u32,
  dstStride: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  let n = gid.y;
  if (k >= 256u || n >= U.n) {
    return;
  }
  A[U.dstOff + n * U.dstStride + k] = A[U.srcOff + n * U.srcStride + k] + A[U.deltaOff + n * U.deltaStride + 2u + k];
}
