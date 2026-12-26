struct Ray { o: vec4f, d: vec4f, };
@group(1) @binding(0) var<uniform> R: Ray;
@group(1) @binding(1) var<storage, read_write> H: array<vec4f, 2>;
@compute @workgroup_size(1)
fn main() {
  let t = traceStone(R.o.xyz, R.d.xyz, 100.0);
  if (t < 0.0) { H[0] = vec4f(0.0, 0.0, 0.0, -1.0); H[1] = vec4f(0.0); return; }
  let p = R.o.xyz + R.d.xyz * t; H[0] = vec4f(p, t); H[1] = vec4f(nrmStone(p, P.grid.w * 3.0), attrStone(p).x);
}
