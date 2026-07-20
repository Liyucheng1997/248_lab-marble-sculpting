# 大理石雕刻工坊

在浏览器里像真正的雕塑家一样，把一块毛石料雕成想要的样子。

## 运行

```bash
npm install
npm run dev
```

打开 http://localhost:5173 ，左键雕刻、右键旋转、滚轮缩放、Ctrl+Z 撤销。

## 技术要点

- **实心体积雕刻**：96×120×96 体素密度场（`src/field.js`），石头是真正的实体，凿掉的部分永久消失。
- **分块 Surface Nets**（`src/mesher.js`）：只重建被凿动的 16³ 区块，法线取自密度梯度，雕刻实时流畅、无接缝。
- **五种工具**（`src/main.js` applyTool）：尖凿（深啄、断口带崩裂噪声）、平凿（定向椭球削面）、齿凿（三点平行齿痕）、锉刀（浅磨+平滑）、抛光（提升光洁度、降低粗糙度）。
- **材质**（`src/material.js`）：程序化大理石纹（三维噪声扭曲纹脉），风化外皮 vs 新凿石面 vs 抛光镜面由每顶点 `aSurf` 属性混合。
- **雕刻反馈**：WebAudio 合成的凿击/摩擦声（`src/audio.js`）、碎屑粒子（`src/particles.js`）、凿子模型回弹动画。
- **学习辅助**：半透明参考轮廓（半身像/石壶，`src/targets.js`）、完成度与误凿统计、左右对称模式、25 步撤销。

## 开发辅助

- `vite.config.js` 提供 `POST /__snap`（仅开发期）：把画布截图存为 `snap.jpg`，供自动化验证渲染效果。
- 浏览器控制台可用 `window.__app`（field / mesher / carveAt / snap）做调试。
