# 大理石雕刻工坊

每块石头里都有一尊雕像。雕刻，是把它放出来。

![开场](docs/cover.jpg)
![蒙纱贞女](docs/veiled.jpg)

在万神殿式的圆厅里，对着一块采石场毛料下凿。画面由 WebGPU 实时路径追踪，三尊雕像全部由代码建模，没有使用任何扫描模型或贴图。

## 运行

```bash
npm install
npm run dev
```

需要支持 WebGPU 的浏览器（新版 Chrome、Edge、Safari），建议独立显卡。集成显卡和手机会自动改用 192×256×192 的石料；加 `?q=low` 可以手动切换。

## 操作

| 操作 | 方式 |
| --- | --- |
| 雕刻 | 左键按住石头拖动 |
| 旋转 / 缩放 | 右键（或空白处左键）拖动 / 滚轮 |
| 换工具 / 大小 | `1`–`6` / `[` `]` |
| 自动雕刻 | 空格；也可以拖动时间轴在石料与成像之间来回 |
| 透视石中之像 | `X` |
| 移动太阳 | 按住 `L` 拖动 |
| 撤销 / 照片 / 隐藏界面 | `Z` / `P` / `H` |

「保护石中之像」打开时，凿子会停在雕像表面，不同工具留下不同的余量和痕迹；关掉它就可能凿坏。作品可以导出为封闭的 STL，用于 3D 打印。

## 实现

- `src/stone.js`、`src/shaders/stone.wgsl`：384×512×384 的距离场石料。凿击是带护形余量的 CSG；时间轴是三层沃罗诺伊碎块加齿凿、平凿、打磨，播放时只重算此刻崩落的那几块。
- `src/shaders/trace.wgsl`：路径追踪。大理石用体内随机游走计算次表面散射，天眼、日光与补光直接采样。
- `src/renderer.js`：时域累积、边缘保持滤波、TAA；镜头静止后切换为带景深的无偏累积。内部分辨率按 GPU 耗时自动调整。
- `src/fx.js`：碎石、石尘、光尘与凿锤。
- `src/export.js`：Surface Nets 网格化与 STL 导出。

### 雕像建模（`tools/sculpt/`，需要 Python + numpy + numba + Pillow）

- `head.py`：解剖截面经薄板样条拟合成面部大形，再精雕眼睑、唇、鼻、耳。
- `hair.py`：逐缕生成的卷发、桂叶和羽毛。
- `cloth.py`：XPBD 布料模拟，用于面纱和迎风的衣褶。
- `apollo.py`、`veiled.py`、`nike.py`：三尊作品。

```bash
python tools/sculpt/export.py apollo   # 生成 public/statues/apollo.bin
```

### 测试

开发服务器运行时：`python tools/play.py 输出目录` 走一遍雕刻、撤销、播放、导出流程；`python tools/perf.py 输出目录` 记录自动雕刻全程的帧率。
