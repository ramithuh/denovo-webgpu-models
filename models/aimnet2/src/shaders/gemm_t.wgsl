// Reverse of a dense layer: out[r, k] = sum_m gz[r, m] * w[m, k], where gz is the gradient
// with respect to the layer's pre-activations. With mulDgelu the result is multiplied by
// GELU'(zPrev[r, k]), which makes it the pre-activation gradient of the layer below.
struct Params {
  n: u32,
  nin: u32,
  nout: u32,
  gOff: u32, // gz, stride nout (ignored when seed == 1)
  wOff: u32, // W: weight (nout x nin)
  outOff: u32, // stride nin
  zPrevOff: u32, // pre-activations of the layer below, stride nin
  mulDgelu: u32,
  seed: u32, // 1: gz is identically 1 (dE/dE_atom)
}
@group(0) @binding(0) var<uniform> U: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  let r = gid.y;
  if (k >= U.nin || r >= U.n) {
    return;
  }
  var s = 0.0;
  if (U.seed == 1u) {
    for (var m = 0u; m < U.nout; m++) {
      s += W[U.wOff + m * U.nin + k];
    }
  } else {
    let g = U.gOff + r * U.nout;
    let m4 = U.nout - (U.nout % 4u);
    var acc = vec4<f32>(0.0);
    for (var m = 0u; m < m4; m += 4u) {
      let w = U.wOff + m * U.nin + k;
      acc += vec4<f32>(A[g + m], A[g + m + 1u], A[g + m + 2u], A[g + m + 3u]) *
        vec4<f32>(W[w], W[w + U.nin], W[w + 2u * U.nin], W[w + 3u * U.nin]);
    }
    for (var m = m4; m < U.nout; m++) {
      s += A[g + m] * W[U.wOff + m * U.nin + k];
    }
    s += (acc.x + acc.y) + (acc.z + acc.w);
  }
  if (U.mulDgelu == 1u) {
    s *= dgelu(A[U.zPrevOff + r * U.nin + k]);
  }
  A[U.outOff + r * U.nin + k] = s;
}
