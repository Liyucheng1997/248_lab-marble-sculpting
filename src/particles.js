// 凿击碎屑：小石屑受重力飞溅、旋转衰减，配合尘雾感的灰白色。
import * as THREE from 'three';

const MAX = 900;

export class ChipParticles {
  constructor(scene) {
    this.pos = new Float32Array(MAX * 3);
    this.vel = new Float32Array(MAX * 3);
    this.life = new Float32Array(MAX); // 0 = 空闲
    this.size = new Float32Array(MAX);
    this.cursor = 0;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    geo.setAttribute('size', new THREE.BufferAttribute(this.size, 1));
    const mat = new THREE.PointsMaterial({
      color: 0xd8d2c4,
      size: 1.6,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.9,
      depthWrite: false,
    });
    this.points = new THREE.Points(geo, mat);
    this.points.frustumCulled = false;
    scene.add(this.points);
  }

  burst(p, n, count, speed = 1) {
    for (let c = 0; c < count; c++) {
      const i = this.cursor;
      this.cursor = (this.cursor + 1) % MAX;
      const i3 = i * 3;
      this.pos[i3] = p.x; this.pos[i3 + 1] = p.y; this.pos[i3 + 2] = p.z;
      // 沿表面法线半球随机喷溅
      const rx = (Math.random() - 0.5) * 2, ry = (Math.random() - 0.5) * 2, rz = (Math.random() - 0.5) * 2;
      let vx = n.x + rx * 0.9, vy = n.y + ry * 0.9 + 0.4, vz = n.z + rz * 0.9;
      const s = (14 + Math.random() * 26) * speed;
      const len = Math.hypot(vx, vy, vz) || 1;
      this.vel[i3] = (vx / len) * s;
      this.vel[i3 + 1] = (vy / len) * s;
      this.vel[i3 + 2] = (vz / len) * s;
      this.life[i] = 0.5 + Math.random() * 0.5;
      this.size[i] = 0.8 + Math.random() * 1.6;
    }
  }

  update(dt) {
    for (let i = 0; i < MAX; i++) {
      if (this.life[i] <= 0) continue;
      this.life[i] -= dt;
      const i3 = i * 3;
      if (this.life[i] <= 0) {
        this.pos[i3 + 1] = -9999;
        continue;
      }
      this.vel[i3 + 1] -= 95 * dt; // 重力
      this.pos[i3] += this.vel[i3] * dt;
      this.pos[i3 + 1] += this.vel[i3 + 1] * dt;
      this.pos[i3 + 2] += this.vel[i3 + 2] * dt;
    }
    this.points.geometry.attributes.position.needsUpdate = true;
  }
}
