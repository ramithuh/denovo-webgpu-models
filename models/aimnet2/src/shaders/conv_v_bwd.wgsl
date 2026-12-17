// Reverse of ConvSV step 2: gradient with respect to T_i[c, :] (overwrites T in place).
//   dT_i[c, 0]    = g[i, scalar column c]
//   dT_i[c, 1..3] = sum_h agh[a, g, h] * 2 * g[i, vector column a * 12 + h] * V_i[a, h, :]
struct Params {
  n: u32,
  nA: u32,
  ginOff: u32, // gradient of the MLP input rows
  ginStride: u32,
  sCol: u32, // first scalar column of this convolution in the MLP input
  vCol: u32, // first vector column
  vOff: u32,
  aghOff: u32,
  tOff: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; // a * 16 + g
  let i = gid.y;
  if (c >= U.nA * NG || i >= U.n) {
    return;
  }
  let a = c / NG;
  let row = U.ginOff + i * U.ginStride;
  var dv = vec3<f32>(0.0);
  for (var h = 0u; h < NH; h++) {
    let w = W[U.aghOff + c * NH + h] * 2.0 * A[row + U.vCol + a * NH + h];
    let v = U.vOff + (i * U.nA * NH + a * NH + h) * 3u;
    dv += w * vec3<f32>(A[v], A[v + 1u], A[v + 2u]);
  }
  let t = U.tOff + (i * U.nA * NG + c) * 4u;
  A[t] = A[row + U.sCol + c];
  A[t + 1u] = dv.x;
  A[t + 2u] = dv.y;
  A[t + 3u] = dv.z;
}
