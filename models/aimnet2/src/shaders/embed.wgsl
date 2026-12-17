// Atomic feature vectors: A[out + n * stride + k] = afv[Z_n, k], k < 256.
struct Params {
  n: u32,
  zOff: u32, // atomic numbers, stored as f32
  afvOff: u32, // W: afv.weight (64 x 256)
  outOff: u32,
  outStride: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  let n = gid.y;
  if (k >= 256u || n >= U.n) {
    return;
  }
  let z = u32(A[U.zOff + n]);
  A[U.outOff + n * U.outStride + k] = W[U.afvOff + z * 256u + k];
}
