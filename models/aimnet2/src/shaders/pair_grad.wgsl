// Geometry reverse pass for every ordered pair (i, j): dE/d(r_j - r_i).
//   D[g, :]  = sum over the five convolutions of sum_a dT_i[a, g, :] * feat_j[a, g]   (= dE/dG_ij[g, :])
//   dE/d gs  = D[g, 0] + D[g, 1..3] . u,     dE/d u = sum_g D[g, 1..3] * gs[g]
//   dE/d d   = sum_g dE/d gs[g] * d gs[g]/d d  +  Coulomb term
//   result   = dE/d d * u + (dE/d u - (dE/d u . u) u) / d
struct Params {
  n: u32,
  rcOff: u32,
  etaOff: u32,
  shiftsOff: u32,
  rcCoulOff: u32,
  t0Off: u32, // dT of the feature convolutions of passes 0, 1, 2
  t1Off: u32,
  t2Off: u32,
  tq1Off: u32, // dT of the charge convolutions of passes 1, 2
  tq2Off: u32,
  in0Off: u32, // pass inputs (features in columns 0..255)
  in0Stride: u32,
  in1Off: u32,
  in2Off: u32,
  in12Stride: u32,
  qCol: u32, // charge column of the pass 1 / 2 inputs
}
@group(0) @binding(0) var<uniform> U: Params;

fn dT(off: u32) -> vec4<f32> {
  return vec4<f32>(A[off], A[off + 1u], A[off + 2u], A[off + 3u]);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i >= U.n || j >= U.n || i == j) {
    return;
  }
  let base = (i * U.n + j) * PAIR_STRIDE;
  let u = vec3<f32>(P[base], P[base + 1u], P[base + 2u]);
  let d = P[base + 3u];
  var gd = 0.0;
  var du = vec3<f32>(0.0);

  let rc = W[U.rcOff];
  if (d < rc) {
    let eta = W[U.etaOff];
    let k = PI / rc;
    let fc = 0.5 * (cos(max(d, 1e-6) * k) + 1.0);
    let dfc = -0.5 * sin(d * k) * k;
    let f0 = U.in0Off + j * U.in0Stride;
    let f1 = U.in1Off + j * U.in12Stride;
    let f2 = U.in2Off + j * U.in12Stride;
    let q1 = A[f1 + U.qCol];
    let q2 = A[f2 + U.qCol];
    for (var g = 0u; g < NG; g++) {
      var D = q1 * dT(U.tq1Off + (i * NG + g) * 4u) + q2 * dT(U.tq2Off + (i * NG + g) * 4u);
      for (var a = 0u; a < 16u; a++) {
        let c = a * NG + g;
        let t = (i * 256u + c) * 4u;
        D += A[f0 + c] * dT(U.t0Off + t) + A[f1 + c] * dT(U.t1Off + t) + A[f2 + c] * dT(U.t2Off + t);
      }
      let t = d - W[U.shiftsOff + g];
      let ex = exp(-eta * t * t);
      let dgs = D.x + dot(D.yzw, u);
      gd += dgs * (ex * fc * (-2.0 * eta * t) + ex * dfc);
      du += D.yzw * (ex * fc);
    }
  }

  let rcCoul = W[U.rcCoulOff];
  let qi = A[U.in2Off + i * U.in12Stride + U.qCol];
  let qj = A[U.in2Off + j * U.in12Stride + U.qCol];
  let xr = min(d / rcCoul, 0.999999);
  let om = 1.0 - xr * xr;
  let fexp = exp(1.0 - 1.0 / om);
  var dfexp = 0.0;
  if (xr < 0.999999) {
    dfexp = fexp * (-2.0 * xr / (om * om)) / rcCoul;
  }
  gd += KC * qi * qj * (-dfexp / d - (1.0 - fexp) / (d * d));

  let r = gd * u + (du - dot(du, u) * u) / d;
  P[base + 20u] = r.x;
  P[base + 21u] = r.y;
  P[base + 22u] = r.z;
}
