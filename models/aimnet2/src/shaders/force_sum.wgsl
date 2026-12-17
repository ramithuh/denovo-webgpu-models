// Forces: F_n = -dE/dx_n = sum_j g[n, j] - sum_i g[i, n], with g[i, j] = dE/d(r_j - r_i) from pair_grad.
struct Params {
  n: u32,
  outOff: u32, // 3 per atom
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  if (n >= U.n) {
    return;
  }
  var f = vec3<f32>(0.0);
  for (var j = 0u; j < U.n; j++) {
    if (j == n) {
      continue;
    }
    let a = (n * U.n + j) * PAIR_STRIDE + 20u;
    let b = (j * U.n + n) * PAIR_STRIDE + 20u;
    f += vec3<f32>(P[a], P[a + 1u], P[a + 2u]) - vec3<f32>(P[b], P[b + 1u], P[b + 2u]);
  }
  A[U.outOff + 3u * n] = f.x;
  A[U.outOff + 3u * n + 1u] = f.y;
  A[U.outOff + 3u * n + 2u] = f.z;
}
