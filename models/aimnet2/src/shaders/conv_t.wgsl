// ConvSV, step 1: T_i[c, :] = sum_j feat_j[c] * gs_ij[g] * (1, u_ij), c = a * 16 + g.
// Also writes the scalar part of the convolution output, T_i[c, 0].
struct Params {
  n: u32,
  nC: u32, // channels: 256 (features) or 16 (charge)
  featOff: u32,
  featStride: u32,
  perChannel: u32, // 1: feat_j[c] is read per channel; 0: one value per atom (charge)
  tOff: u32, // T, 4 floats per (atom, channel)
  outOff: u32,
  outStride: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let i = gid.y;
  if (c >= U.nC || i >= U.n) {
    return;
  }
  let g = c % NG;
  var acc = vec4<f32>(0.0);
  for (var j = 0u; j < U.n; j++) {
    let base = (i * U.n + j) * PAIR_STRIDE;
    let g0 = P[base + 4u + g];
    if (g0 == 0.0) {
      continue;
    }
    let f = A[U.featOff + j * U.featStride + c * U.perChannel];
    acc += f * (g0 * vec4<f32>(1.0, P[base], P[base + 1u], P[base + 2u]));
  }
  let t = U.tOff + (i * U.nC + c) * 4u;
  A[t] = acc.x;
  A[t + 1u] = acc.y;
  A[t + 2u] = acc.z;
  A[t + 3u] = acc.w;
  A[U.outOff + i * U.outStride + c] = acc.x;
}
