// 大理石材质：在 MeshStandardMaterial 上注入三平面程序化石纹。
// aSurf.x = fresh（0 风化外皮 → 1 新凿石面），aSurf.y = polish（抛光度）。
import * as THREE from 'three';

export function createMarbleMaterial() {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.85,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });

  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>
        attribute vec2 aSurf;
        varying vec2 vSurf;
        varying vec3 vObjPos;`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        vSurf = aSurf;
        vObjPos = position;`);

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec2 vSurf;
        varying vec3 vObjPos;

        float mhash(vec3 p) {
          p = fract(p * 0.3183099 + 0.1);
          p *= 17.0;
          return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
        }
        float mnoise(vec3 p) {
          vec3 i = floor(p), f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(mhash(i), mhash(i + vec3(1,0,0)), f.x),
                mix(mhash(i + vec3(0,1,0)), mhash(i + vec3(1,1,0)), f.x), f.y),
            mix(mix(mhash(i + vec3(0,0,1)), mhash(i + vec3(1,0,1)), f.x),
                mix(mhash(i + vec3(0,1,1)), mhash(i + vec3(1,1,1)), f.x), f.y),
            f.z);
        }
        float mfbm(vec3 p) {
          float s = 0.0, a = 0.5;
          for (int i = 0; i < 4; i++) { s += a * mnoise(p); p *= 2.13; a *= 0.5; }
          return s;
        }`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        {
          vec3 p = vObjPos;
          // —— 内部大理石：暖白底 + 扭曲灰纹脉络 + 细晶斑 ——
          float warp = mfbm(p * 0.055) * 9.0;
          float veinBand = sin(p.x * 0.32 + p.y * 0.18 + warp);
          float vein = 1.0 - smoothstep(0.0, 0.55, abs(veinBand));
          float vein2Band = sin(p.y * 0.21 - p.z * 0.26 + mfbm(p * 0.041 + 7.3) * 8.0);
          float vein2 = 1.0 - smoothstep(0.0, 0.4, abs(vein2Band));
          float grain = mfbm(p * 0.9);
          vec3 marble = vec3(0.93, 0.91, 0.86);
          marble = mix(marble, vec3(0.62, 0.63, 0.66), vein * 0.55);
          marble = mix(marble, vec3(0.55, 0.53, 0.5), vein2 * 0.35);
          marble += (grain - 0.5) * 0.07;
          // 抛光让石色更深润
          marble = mix(marble, marble * vec3(0.88, 0.9, 0.94), vSurf.y * 0.5);

          // —— 风化外皮：土黄斑驳粗皮 ——
          float dirt = mfbm(p * 0.16);
          float pits = mfbm(p * 0.55);
          vec3 skin = mix(vec3(0.42, 0.36, 0.26), vec3(0.63, 0.57, 0.44), dirt);
          skin *= 0.78 + pits * 0.32;

          float freshT = smoothstep(0.12, 0.75, vSurf.x);
          diffuseColor.rgb *= mix(skin, marble, freshT);
        }`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        {
          vec3 p = vObjPos;
          float freshT = smoothstep(0.12, 0.75, vSurf.x);
          float micro = mfbm(p * 1.3);
          // 风化皮最糙，新凿面次之，抛光后趋近镜面
          float r = mix(0.96, 0.8 + micro * 0.15, freshT);
          r = mix(r, 0.18 + micro * 0.1, clamp(vSurf.y, 0.0, 1.0));
          roughnessFactor = clamp(r, 0.05, 1.0);
        }`);
  };

  // 让 aSurf 属性参与程序编译缓存区分
  mat.customProgramCacheKey = () => 'marble-v1';
  return mat;
}

export function createGhostMaterial() {
  return new THREE.MeshBasicMaterial({
    color: 0x6aa8dd,
    transparent: true,
    opacity: 0.085,
    depthWrite: false,
    depthTest: false,
    side: THREE.FrontSide,
    blending: THREE.AdditiveBlending,
  });
}
