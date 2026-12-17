// ConvSV, step 2: V_i[a, h, :] = sum_g agh[a, g, h] * T_i[a, g, 1..3]; output |V_i[a, h]|^2.
struct Params {
  n: u32,
  nA: u32, // 16 (features) or 1 (charge)
  tOff: u32,
  vOff: u32, // V, 3 floats per (atom, a, h)
  aghOff: u32, // W: agh (nA x 16 x 12)
  outOff: u32, // first vector column of the convolution output
  outStride: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; // a * 12 + h
  let i = gid.y;
  if (c >= U.nA * NH || i >= U.n) {
    return;
  }
  let a = c / NH;
  let h = c % NH;
  var v = vec3<f32>(0.0);
  for (var g = 0u; g < NG; g++) {
    let w = W[U.aghOff + (a * NG + g) * NH + h];
    let t = U.tOff + (i * U.nA * NG + a * NG + g) * 4u;
    v += w * vec3<f32>(A[t + 1u], A[t + 2u], A[t + 3u]);
  }
  let o = U.vOff + (i * U.nA * NH + c) * 3u;
  A[o] = v.x;
  A[o + 1u] = v.y;
  A[o + 2u] = v.z;
  A[U.outOff + i * U.outStride + c] = dot(v, v);
}
