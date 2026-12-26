// WebGPU 设备与小工具
export async function initGPU() {
  if (!navigator.gpu) throw new Error('no-webgpu');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no-adapter');
  const L = adapter.limits, need = 384 * 512 * 384 * 4;
  const mobile = /Android|iPhone|iPad/i.test(navigator.userAgent);
  const force = new URLSearchParams(location.search).get('q');
  const hi = force !== 'low' && !mobile && L.maxStorageBufferBindingSize >= need && L.maxBufferSize >= need && adapter.info?.vendor !== 'intel';
  const lim = Math.max(hi ? need : need / 8, 128 << 20);
  const device = await adapter.requestDevice({
    requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
    requiredLimits: { maxStorageBufferBindingSize: Math.min(lim, L.maxStorageBufferBindingSize), maxBufferSize: Math.min(Math.max(lim, 256 << 20), L.maxBufferSize) },
  });
  device.addEventListener('uncapturederror', (e) => { console.error('[gpu]', e.error.message); (window.__gpuErrors ??= []).push(e.error.message); });
  return { device, hi, mobile };
}

const T = {
  u: { buffer: { type: 'uniform' } }, sr: { buffer: { type: 'read-only-storage' } }, sw: { buffer: { type: 'storage' } },
  t: { texture: { sampleType: 'float' } }, tu: { texture: { sampleType: 'unfilterable-float' } }, t3: { texture: { sampleType: 'float', viewDimension: '3d' } },
  o: { storageTexture: { access: 'write-only', format: 'rgba16float' } }, s: { sampler: { type: 'filtering' } },
};
export function layout(device, spec, vis = GPUShaderStage.COMPUTE) {
  return device.createBindGroupLayout({ entries: spec.map((k, i) => k && { binding: i, visibility: vis, ...T[k] }).filter(Boolean) });
}
export function group(device, lay, res) {
  return device.createBindGroup({ layout: lay, entries: res.map((r, i) => r && { binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r instanceof GPUTexture ? r.createView() : r }).filter(Boolean) });
}
export function compute(device, code, lays, entry = 'main') {
  return device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: lays }), compute: { module: device.createShaderModule({ code }), entryPoint: entry } });
}
