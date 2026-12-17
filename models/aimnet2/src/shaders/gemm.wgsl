// Dense layer for all atoms: z[r, m] = b[m] + sum_k x[r, k] * w[m, k]; optionally h = GELU(z).
struct Params {
  n: u32,
  nin: u32,
  nout: u32,
  xOff: u32, // input rows, stride nin
  wOff: u32, // W: weight (nout x nin)
  bOff: u32, // W: bias (nout)
  zOff: u32, // pre-activations, stride nout
  hOff: u32, // activations, stride nout (only written when act == 1)
  act: u32,
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  let r = gid.y;
  if (m >= U.nout || r >= U.n) {
    return;
  }
  let x = U.xOff + r * U.nin;
  let w = U.wOff + m * U.nin;
  let n4 = U.nin - (U.nin % 4u);
  var acc = vec4<f32>(0.0);
  for (var k = 0u; k < n4; k += 4u) {
    acc += vec4<f32>(A[x + k], A[x + k + 1u], A[x + k + 2u], A[x + k + 3u]) *
      vec4<f32>(W[w + k], W[w + k + 1u], W[w + k + 2u], W[w + k + 3u]);
  }
  var tail = 0.0;
  for (var k = n4; k < U.nin; k++) {
    tail += A[x + k] * W[w + k];
  }
  let z = W[U.bOff + m] + (((acc.x + acc.y) + (acc.z + acc.w)) + tail);
  A[U.zOff + r * U.nout + m] = z;
  if (U.act == 1u) {
    A[U.hOff + r * U.nout + m] = gelu(z);
  }
}
