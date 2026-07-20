import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { VoxelField } from './field.js';
import { ChunkedMesher } from './mesher.js';
import { createMarbleMaterial, createGhostMaterial } from './material.js';
import { ChipParticles } from './particles.js';
import { SculptAudio } from './audio.js';
import { fillTarget } from './targets.js';

// ---------- 基础场景 ----------
const W = 96, H = 120, D = 96;
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1b1c21);
scene.fog = new THREE.Fog(0x1b1c21, 380, 760);

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.55;

const camera = new THREE.PerspectiveCamera(42, innerWidth / innerHeight, 1, 2000);
camera.position.set(135, 25, 175);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0, 0);
controls.maxDistance = 520;
controls.minDistance = 60;
controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.ROTATE };

const keyLight = new THREE.DirectionalLight(0xfff2dd, 2.6);
keyLight.position.set(160, 220, 120);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.left = -140; keyLight.shadow.camera.right = 140;
keyLight.shadow.camera.top = 180; keyLight.shadow.camera.bottom = -120;
keyLight.shadow.camera.far = 700;
keyLight.shadow.bias = -0.0015;
keyLight.shadow.normalBias = 1.5;
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x9fb4d8, 0.5);
fillLight.position.set(-150, 60, -100);
scene.add(fillLight);
scene.add(new THREE.AmbientLight(0x404448, 0.7));

// 展台与地面
const STONE_OFFSET = new THREE.Vector3(-(W - 1) / 2, -60, -(D - 1) / 2);
const pedestal = new THREE.Mesh(
  new THREE.CylinderGeometry(58, 66, 30, 48),
  new THREE.MeshStandardMaterial({ color: 0x3a3b40, roughness: 0.9 })
);
pedestal.position.y = -67;
pedestal.receiveShadow = pedestal.castShadow = true;
scene.add(pedestal);
const ground = new THREE.Mesh(
  new THREE.CircleGeometry(600, 64).rotateX(-Math.PI / 2),
  new THREE.MeshStandardMaterial({ color: 0x232428, roughness: 0.95 })
);
ground.position.y = -82;
ground.receiveShadow = true;
scene.add(ground);

// ---------- 石料与网格 ----------
const field = new VoxelField(W, H, D);
field.initBlock(Math.random() * 100);
const marble = createMarbleMaterial();
const mesher = new ChunkedMesher(field, marble);
mesher.group.position.copy(STONE_OFFSET);
scene.add(mesher.group);
mesher.markAll();
mesher.update(Infinity);

// 参考轮廓
const ghostField = new VoxelField(W, H, D);
const ghostMesher = new ChunkedMesher(ghostField, createGhostMaterial(), 32);
ghostMesher.group.position.copy(STONE_OFFSET);
ghostMesher.group.renderOrder = 5;
scene.add(ghostMesher.group);

function rebuildGhost(name) {
  fillTarget(ghostField, name);
  ghostMesher.markAll();
  ghostMesher.update(Infinity);
  ghostMesher.group.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = false; });
}

// ---------- 工具与交互 ----------
const audio = new SculptAudio();
const particles = new ChipParticles(scene);

const ui = {
  tool: 'point',
  size: 1,
  strength: 1,
  symmetry: false,
  ghost: true,
  target: 'bust',
};

const TOOLS = {
  point:  { interval: 95,  spacing: 2.0, hard: true },
  flat:   { interval: 110, spacing: 3.5, hard: true },
  tooth:  { interval: 105, spacing: 2.6, hard: true },
  rasp:   { interval: 0,   spacing: 1.2, hard: false },
  polish: { interval: 0,   spacing: 1.2, hard: false },
};

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2(-10, -10);
let carving = false;
let lastStrikeTime = 0;
let lastStrikePos = null; // 场坐标
let dragDir = new THREE.Vector3(1, 0, 0);
let journal = null;
let strokeAABB = null;
const undoStack = [];
let scoreDirty = true;

// 光标指示环
const cursorRing = new THREE.Mesh(
  new THREE.RingGeometry(1, 1.15, 40),
  new THREE.MeshBasicMaterial({ color: 0xecd9ac, transparent: true, opacity: 0.7, side: THREE.DoubleSide, depthTest: false })
);
cursorRing.visible = false;
cursorRing.renderOrder = 10;
scene.add(cursorRing);

// 简易凿子模型（悬停时贴着石面，敲击有回弹）
const chiselGroup = new THREE.Group();
{
  const steel = new THREE.MeshStandardMaterial({ color: 0x9aa0a8, roughness: 0.35, metalness: 0.9 });
  const tip = new THREE.Mesh(new THREE.ConeGeometry(1.1, 5, 8), steel);
  tip.position.y = 2.5; tip.rotation.x = Math.PI;
  const shank = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.1, 26, 8), steel);
  shank.position.y = 5 + 13 - 2.5;
  const head = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.3, 3, 8), steel);
  head.position.y = 5 + 26 - 1;
  chiselGroup.add(tip, shank, head);
  chiselGroup.visible = false;
}
scene.add(chiselGroup);
let chiselRecoil = 0;

function mergeAABB(a, b) {
  if (!a) return b.slice();
  return [
    Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2]),
    Math.max(a[3], b[3]), Math.max(a[4], b[4]), Math.max(a[5], b[5]),
  ];
}

function pickSurface() {
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(mesher.group.children, false);
  return hits.length ? hits[0] : null;
}

function toField(worldP) {
  return worldP.clone().sub(STONE_OFFSET);
}

// 执行一次工具作用（场坐标系）
function applyTool(fp, fn, tangent, sizeMul, strengthMul) {
  const t = ui.tool;
  let bitan = new THREE.Vector3().crossVectors(fn, tangent);
  if (bitan.lengthSq() < 1e-4) bitan.set(0, 1, 0).cross(fn);
  bitan.normalize();
  const tan = new THREE.Vector3().crossVectors(bitan, fn).normalize();
  let totalRemoved = 0;
  const push = (r) => { totalRemoved += r.removed; strokeAABB = mergeAABB(strokeAABB, r.aabb); mesher.markDirty(r.aabb); };

  if (t === 'point') {
    const r = 2.4 * sizeMul;
    const depth = r * 0.65 * strengthMul;
    const c = fp.clone().addScaledVector(fn, -depth);
    push(field.carveSphere(c.x, c.y, c.z, r, 0.45, journal));
  } else if (t === 'flat') {
    const rt = 6.5 * sizeMul, rb = 4 * sizeMul, rn = 2.2 * strengthMul;
    const c = fp.clone().addScaledVector(fn, -rn * 0.45);
    push(field.carveEllipsoid(c.x, c.y, c.z, rt, rb, rn,
      [fn.x, fn.y, fn.z], [tan.x, tan.y, tan.z], [bitan.x, bitan.y, bitan.z], 0.18, journal));
  } else if (t === 'tooth') {
    const r = 1.6 * sizeMul, gap = 2.6 * sizeMul;
    for (let k = -1; k <= 1; k++) {
      const c = fp.clone().addScaledVector(bitan, k * gap).addScaledVector(fn, -r * 0.8 * strengthMul);
      push(field.carveSphere(c.x, c.y, c.z, r, 0.3, journal));
    }
  } else if (t === 'rasp') {
    const r = 4.5 * sizeMul;
    const c = fp.clone().addScaledVector(fn, r * 0.72);
    push(field.carveSphere(c.x, c.y, c.z, r, 0.06, journal));
    push(field.smoothRegion(fp.x, fp.y, fp.z, r * 1.2, 0.3 * strengthMul, 0.03, journal));
  } else if (t === 'polish') {
    const r = 5.5 * sizeMul;
    push(field.smoothRegion(fp.x, fp.y, fp.z, r, 0.22 * strengthMul, 0.16, journal));
  }
  return totalRemoved;
}

function doStrike(hit) {
  const fp = toField(hit.point);
  const fn = hit.face.normal.clone(); // 网格无旋转，法线即场方向
  // 拖动方向作为切向（首凿用相机右方向）
  if (lastStrikePos) {
    const d = fp.clone().sub(lastStrikePos);
    if (d.lengthSq() > 0.2) dragDir.copy(d).normalize();
  } else {
    dragDir.set(1, 0, 0).applyQuaternion(camera.quaternion);
  }
  lastStrikePos = fp.clone();

  const removed = applyTool(fp, fn, dragDir, ui.size, ui.strength);
  if (ui.symmetry) {
    const mfp = fp.clone(); mfp.x = (W - 1) - mfp.x;
    const mfn = fn.clone(); mfn.x = -mfn.x;
    const mtan = dragDir.clone(); mtan.x = -mtan.x;
    applyTool(mfp, mfn, mtan, ui.size, ui.strength);
  }

  const tool = TOOLS[ui.tool];
  if (tool.hard) {
    const intensity = 0.6 + 0.4 * ui.strength;
    audio.strike(intensity, true);
    particles.burst(hit.point, hit.face.normal, Math.min(26, 6 + removed * 0.15), 0.8 + ui.strength * 0.5);
    chiselRecoil = 1;
  }
  scoreDirty = true;
}

function beginStroke() {
  journal = { touched: new Set(), indices: [], f: [], fresh: [], polish: [] };
  strokeAABB = null;
  carving = true;
  lastStrikePos = null;
}

function endStroke() {
  if (journal && journal.indices.length) {
    journal.aabb = strokeAABB;
    journal.touched = null; // 释放
    undoStack.push(journal);
    if (undoStack.length > 25) undoStack.shift();
  }
  journal = null;
  carving = false;
  audio.stopScrape();
}

function undo() {
  const j = undoStack.pop();
  if (!j) return;
  for (let k = 0; k < j.indices.length; k++) {
    const i = j.indices[k];
    field.f[i] = j.f[k];
    field.fresh[i] = j.fresh[k];
    field.polish[i] = j.polish[k];
  }
  if (j.aabb) mesher.markDirty(j.aabb);
  scoreDirty = true;
}

// ---------- 指针事件 ----------
canvas.addEventListener('pointermove', (e) => {
  pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
});
canvas.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  audio.ensure();
  pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  const hit = pickSurface();
  if (!hit) return;
  beginStroke();
  const tool = TOOLS[ui.tool];
  if (tool.hard) {
    doStrike(hit);
    lastStrikeTime = performance.now();
  }
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointerup', () => { if (carving) endStroke(); });
canvas.addEventListener('pointercancel', () => { if (carving) endStroke(); });

addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
});

// ---------- UI 绑定 ----------
document.querySelectorAll('#tools .tool').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#tools .tool').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    ui.tool = btn.dataset.tool;
  });
});
document.getElementById('size').addEventListener('input', (e) => (ui.size = +e.target.value));
document.getElementById('strength').addEventListener('input', (e) => (ui.strength = +e.target.value));
document.getElementById('symmetry').addEventListener('change', (e) => (ui.symmetry = e.target.checked));
document.getElementById('ghost').addEventListener('change', (e) => {
  ui.ghost = e.target.checked;
  ghostMesher.group.visible = ui.ghost && ui.target !== 'none';
});
document.getElementById('target').addEventListener('change', (e) => {
  ui.target = e.target.value;
  rebuildGhost(ui.target);
  ghostMesher.group.visible = ui.ghost && ui.target !== 'none';
  resetScoreBaseline();
  document.getElementById('stats').classList.toggle('hidden', ui.target === 'none');
});
document.getElementById('undo').addEventListener('click', undo);
document.getElementById('reset').addEventListener('click', () => {
  field.initBlock(Math.random() * 100);
  undoStack.length = 0;
  mesher.markAll();
  mesher.update(Infinity);
  resetScoreBaseline();
});

// ---------- 完成度评分 ----------
let outsideBaseline = 1, targetTotal = 1;
function countScore() {
  let outside = 0, missing = 0;
  const f = field.f, gf = ghostField.f, n = f.length;
  for (let i = 0; i < n; i++) {
    const solid = f[i] > 0, want = gf[i] > 0;
    if (solid && !want) outside++;
    else if (!solid && want) missing++;
  }
  return { outside, missing };
}
function resetScoreBaseline() {
  if (ui.target === 'none') return;
  const { outside } = countScore();
  outsideBaseline = Math.max(1, outside);
  let t = 0;
  for (let i = 0; i < ghostField.f.length; i++) if (ghostField.f[i] > 0) t++;
  targetTotal = Math.max(1, t);
  scoreDirty = true;
}
let lastScoreTime = 0;
function updateScore(now) {
  if (ui.target === 'none' || !scoreDirty || now - lastScoreTime < 1200) return;
  lastScoreTime = now;
  scoreDirty = false;
  const { outside, missing } = countScore();
  const progress = Math.max(0, Math.min(1, 1 - outside / outsideBaseline));
  const mistake = missing / targetTotal;
  document.getElementById('progress').textContent = (progress * 100).toFixed(1) + '%';
  document.getElementById('mistake').textContent = (mistake * 100).toFixed(1) + '%';
}

rebuildGhost(ui.target);
resetScoreBaseline();

// ---------- 主循环 ----------
const clock = new THREE.Clock();
const camRight = new THREE.Vector3();
const UP = new THREE.Vector3(0, 1, 0);
const FWD = new THREE.Vector3(0, 0, 1);

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  const now = performance.now();
  controls.update();

  const hit = pickSurface();

  // 光标环与凿子跟随
  if (hit) {
    const n = hit.face.normal;
    cursorRing.visible = true;
    const ringR = (ui.tool === 'polish' ? 5.5 : ui.tool === 'rasp' ? 4.5 : ui.tool === 'flat' ? 6.5 : 2.6) * ui.size;
    cursorRing.scale.setScalar(ringR);
    cursorRing.position.copy(hit.point).addScaledVector(n, 0.4);
    cursorRing.quaternion.setFromUnitVectors(FWD, n);

    const showChisel = TOOLS[ui.tool].hard;
    chiselGroup.visible = showChisel;
    if (showChisel) {
      camRight.set(1, 0, 0).applyQuaternion(camera.quaternion);
      const axis = n.clone().multiplyScalar(0.85).addScaledVector(camRight, 0.22).addScaledVector(UP, 0.4).normalize();
      chiselRecoil = Math.max(0, chiselRecoil - dt * 9);
      const recoilOff = Math.sin(chiselRecoil * Math.PI) * 2.2;
      chiselGroup.position.copy(hit.point).addScaledVector(axis, recoilOff);
      chiselGroup.quaternion.setFromUnitVectors(UP, axis);
    }
  } else {
    cursorRing.visible = false;
    chiselGroup.visible = false;
  }

  // 持续雕刻
  if (carving && hit) {
    const tool = TOOLS[ui.tool];
    if (tool.hard) {
      const fp = toField(hit.point);
      const moved = lastStrikePos ? fp.distanceTo(lastStrikePos) : Infinity;
      if (now - lastStrikeTime >= tool.interval && moved >= tool.spacing * ui.size) {
        doStrike(hit);
        lastStrikeTime = now;
      }
    } else {
      doStrike(hit);
      audio.scrape(0.7);
    }
  } else if (carving && !hit) {
    audio.stopScrape();
  }

  mesher.update(24);
  particles.update(dt);
  updateScore(now);
  renderer.render(scene, camera);
}
animate();

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// 隐藏标签页时 RAF 会被挂起，退回 setTimeout 保持运行（也便于自动化验证）
setInterval(() => {
  if (document.hidden) {
    mesher.update(48);
    renderer.render(scene, camera);
  }
}, 250);

// 调试钩子（自动化测试用）
window.__app = {
  field, mesher, camera, scene, renderer, ghostMesher,
  carveAt(x, y, z, r) {
    const res = field.carveSphere(x, y, z, r, 0.45, null);
    mesher.markDirty(res.aabb);
    mesher.update(Infinity);
    return res.removed;
  },
  snap(q = 0.6) {
    mesher.update(Infinity);
    renderer.render(scene, camera);
    return renderer.domElement.toDataURL('image/jpeg', q);
  },
};
