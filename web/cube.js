// The voxel cube: 7x7x7 instanced boxes that assemble from scattered pieces (assembly = 0..1, also the model
// download progress) and whose outer voxels push out and light up with 16 audio band levels.
import * as THREE from "./vendor/three.module.min.js";

const eo = (x) => 1 - Math.pow(1 - x, 4);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));

export class Cube {
  constructor(canvas, { reducedMotion = false } = {}) {
    this.reduced = reducedMotion;
    this.bands = new Float32Array(16);
    this.assembly = 0;      // current (animated)
    this.target = 1;        // where assembly is heading
    this.snap = false;      // jump straight to target (progress bar mode follows it closely)
    this.dim = 0;           // 0 = normal, 1 = dimmed (local app not running)
    this.dimNow = 0;
    this.level = 0;
    this.t = 0;
    try {
      this.R = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "low-power" });
    } catch (e) { this.R = null; return; } // no WebGL: the page still works, without the cube
    const R = this.R;
    R.setPixelRatio(Math.min(devicePixelRatio, 2));
    R.setClearColor(0x000000, 0);
    this.S = new THREE.Scene();
    this.C = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
    const N = 7, sp = 0.3, half = (N - 1) * sp / 2;
    this.N = N; this.half = half;
    const mat = new THREE.MeshLambertMaterial({ color: 0xffffff });
    this.S.add(new THREE.AmbientLight(0xffffff, 1.1));
    const d1 = new THREE.DirectionalLight(0xffffff, 2.8); d1.position.set(3, 5, 4); this.S.add(d1);
    const d2 = new THREE.DirectionalLight(0x5ad1ff, 1.1); d2.position.set(-4, -2, -3); this.S.add(d2);
    this.mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.17, 0.17, 0.17), mat, N * N * N);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.root = new THREE.Group();
    this.root.add(this.mesh);
    this.S.add(this.root);
    this.home = []; this.scat = []; this.face = []; this.delay = [];
    let seed = 12345;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
    for (let x = 0; x < N; x++) for (let y = 0; y < N; y++) for (let z = 0; z < N; z++) {
      const h = new THREE.Vector3(x * sp - half, y * sp - half, z * sp - half);
      this.home.push(h);
      const d = new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
      this.scat.push(d.multiplyScalar(3 + rnd() * 4));
      this.face.push(x === 0 || y === 0 || z === 0 || x === N - 1 || y === N - 1 || z === N - 1);
      const i = this.home.length - 1;
      this.delay.push((h.y + half) / (2 * half) * 0.35 + ((i * 7919) % 97) / 97 * 0.15);
    }
    this.edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(N * sp + 0.15, N * sp + 0.15, N * sp + 0.15)),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0 }));
    this.root.add(this.edges);
    this.m4 = new THREE.Matrix4(); this.q = new THREE.Quaternion(); this.sc = new THREE.Vector3(); this.pos = new THREE.Vector3();
    this.n = new THREE.Vector3(); this.col = new THREE.Color();
    this.A = new THREE.Color(0xb7ff5a); this.B = new THREE.Color(0x5ad1ff); this.W = new THREE.Color(0x3a4256);
    this.resize();
  }

  get ok() { return !!this.R; }

  resize() {
    if (!this.R) return;
    const el = this.R.domElement, w = el.clientWidth, h = el.clientHeight;
    this.R.setSize(w, h, false);
    this.C.aspect = w / h;
    // keep the cube about the same size relative to the narrow side
    const dist = w < h ? 9.5 * Math.min(1.9, h / w * 0.85) : 9.5;
    this.C.position.set(0, 0.15, dist);
    this.C.lookAt(0, 0, 0);
    this.C.updateProjectionMatrix();
  }

  // screen box of the cube (CSS px, relative to the canvas) for the click target
  screenBox() {
    if (!this.R) return null;
    const el = this.R.domElement, r = 1.25;
    const c = new THREE.Vector3(0, 0, 0).project(this.C), e = new THREE.Vector3(r, 0, 0).project(this.C);
    const cx = (c.x * 0.5 + 0.5) * el.clientWidth, cy = (-c.y * 0.5 + 0.5) * el.clientHeight;
    const rx = Math.abs(e.x - c.x) * 0.5 * el.clientWidth;
    return { cx, cy, r: rx };
  }

  frame(dt, bandsFn) {
    if (!this.R) return;
    this.t += dt;
    const t = this.t;
    // assembly: snap mode tracks a progress value, otherwise ease towards the target
    const speed = this.snap ? 3 : 0.45;
    const d = this.target - this.assembly;
    this.assembly += Math.sign(d) * Math.min(Math.abs(d), dt * speed * (this.reduced ? 4 : 1));
    this.dimNow += (this.dim - this.dimNow) * Math.min(1, dt * 4);
    const has = bandsFn && bandsFn(this.bands);
    let s = 0;
    for (let i = 0; i < 16; i++) { if (!has) this.bands[i] *= 0.85; s += this.bands[i]; }
    this.level += (clamp(s / 16 * 2.2) - this.level) * 0.3;
    const P = this.assembly, N = this.N, half = this.half, NB = 16;
    for (let i = 0; i < this.home.length; i++) {
      const h = this.home[i];
      const a = eo(clamp(P * 1.5 - this.delay[i]));
      const pos = this.pos.copy(this.scat[i]).lerp(h, a);
      let sz = 0.15 + 0.85 * a;
      const col = this.col;
      if (this.face[i]) {
        const bi = Math.floor((h.x + half) / (2 * half + 1e-6) * NB * 0.999);
        const yb = (h.y + half) / (2 * half);
        const v = this.bands[bi];
        pos.addScaledVector(this.n.copy(pos).normalize(), v * (0.25 + yb * 0.35) * a);
        sz *= 1 + v * 0.6;
        col.copy(this.W).lerp(this.B, clamp(v * 2)).lerp(this.A, clamp(v * 2 - 0.6)).multiplyScalar(0.5 + 0.5 * a + v * 1.4);
      } else col.copy(this.W).multiplyScalar(0.3 * a);
      col.multiplyScalar(1 - 0.6 * this.dimNow);
      this.m4.compose(pos, this.q, this.sc.set(sz, sz, sz));
      this.mesh.setMatrixAt(i, this.m4);
      this.mesh.setColorAt(i, col);
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.instanceColor.needsUpdate = true;
    this.root.scale.setScalar(1 + this.level * 0.03);
    this.root.rotation.y = this.reduced ? 0.6 : t * 0.18 + 0.6;
    this.root.rotation.x = this.reduced ? 0.45 : 0.45 + Math.sin(t * 0.2) * 0.06;
    this.edges.material.opacity = (0.22 + this.level * 0.2) * clamp(P * 1.4 - 0.4) * (1 - 0.6 * this.dimNow);
    this.R.render(this.S, this.C);
  }
}
