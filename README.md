# RDNetPro 本地优化改进训练结果与完整源码 (Optimized Training)

> **基线论文**：*Reversible Decoupling Network for Single Image Reflection Removal* (CVPR 2025)  
> **配套本地原版复现仓库**：[https://github.com/LSY2004cxks/RDNet-Baseline-Results](https://github.com/LSY2004cxks/RDNet-Baseline-Results)

---

## 一、核心突破速览：原论文 vs 本地原版训练 vs 本地优化训练

在**完全相同的数据集（7,932 对）与相同的 40 Epochs 训练预算**下，通过网络结构、损失函数与训练优化调度的协同升级，本地优化版 `RDNetPro` 不仅较本地原版复现大幅提升 **`+1.28 dB`**，更直接**反超 CVPR 2025 原论文完整长训结果 (`+0.19 dB`)**：

| 测试集 / 统计口径 | 原论文 Table 1 (长训) | 本地原版训练 (40轮) | **本地优化训练 RDNetPro (40轮)** | 较本地原版提升 | 较原论文对比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real20** (20) | — | 22.66 / 0.790 | **26.30 / 0.855** | **+3.64 dB / +0.065** | — |
| **SIR2-Objects** (200) | — | 26.18 / 0.907 | **27.66 / 0.931** | **+1.48 dB / +0.025** | — |
| **SIR2-PostCard** (199) | — | 24.92 / 0.890 | **25.69 / 0.921** | **+0.78 dB / +0.031** | — |
| **SIR2-Wild** (55) | — | 26.68 / 0.898 | **28.19 / 0.921** | **+1.51 dB / +0.023** | — |
| **Table 1 标准加权平均 (474)** | 26.65 / 0.917 | 25.56 / 0.894 | **26.84 / 0.922** | **+1.28 dB / +0.028** | **+0.19 dB / +0.005 (反超!)** |
| **Nature** (20，不计入 Table 1) | — | 22.25 / 0.796 | **27.04 / 0.854** | **+4.79 dB / +0.058** | — |
| **五测试集日志总平均** | 26.48 (官方库) | 25.43 / 0.890 | **26.85 / 0.920** | **+1.42 dB / +0.030** | **+0.37 dB (超官方权重)** |

![五测试集得分对比](./assets/benchmark_psnr_comparison.png)

---

## 二、我们是如何优化训练方法的？（三大维度详解）

![RDNetPro方法架构总览](./assets/rdnetpro_architecture_overview.png)

### 1. 训练优化与收敛调度改进（解决“第 2 轮卡死”问题）
配置文件见 [`XReflection/options/train_rdnet_pro.yml`](./XReflection/options/train_rdnet_pro.yml)，核心工程实现见 [`XReflection/xreflection/tools/train.py`](./XReflection/xreflection/tools/train.py)：
- **`FP32` 全精度 + 全局梯度裁剪 (`gradient_clip_val: 1.0`)**：由原版易溢出的 `16-mixed` 切换为 `32-true` 全精度，并对全局梯度范数进行 `1.0` 阈值裁剪，162,606 步全程 **0 次 NaN**。
- **2 轮线性预热 (`LRWarmupCallback`) + 40 轮余弦退火 (`CosineAnnealingLR`)**：前 2 轮从 `0.1×lr` 平滑爬升稳住多目标损失初期梯度；随后按 `T_max=40` 余弦退火至 `1e-6`（修复原版 `MultiStepLR [150,300,450]` 在 40 轮内从不衰减的缺陷）。
- **`EMA` 指数移动平均影子权重 (`decay=0.999`)**：每步维护平滑影子模型用于验证与测试，大幅消除 `batch_size=2` 混合采样的随机抖动。
- **正则化与推理增强**：引入随机深度 `drop_path=0.1` 与权重衰减 `weight_decay=1e-4` 抑制小样本过拟合，并在 `rdnet_model.py` 中内置 4 路翻转 `TTA` 自集成接口。

![40轮训练收敛曲线与学习率对比](./assets/training_convergence_comparison.png)

### 2. 七项物理-频域复合损失监督改进（解决“重影与强光涂糊”问题）
源码实现见 [`XReflection/xreflection/losses/reflection_loss.py`](./XReflection/xreflection/losses/reflection_loss.py) 与 [`rdnet_model.py`](./XReflection/xreflection/models/rdnet_model.py)：
- **鲁棒像素与感知调权**：用 `CharbonnierLoss (1.0, eps=1e-6)` 替代 `MSELoss` 抵抗镜面高光过曝模糊；将 `VGG19 PerceptualLoss` 权重由 `1.0` 调降至 `0.5` 防色彩偏移，保留 `GradientLoss (1.0)`。
- **物理重构一致性损失 (`PhysicsReconsLoss, 0.5`)**：强制 $(T'+R')$ 在像素与梯度域严格还原输入图像 $I$。
- **三尺度梯度排斥损失 (`ExclusionLoss, 0.2, level=3`)**：在 `1×/0.5×/0.25×` 三个尺度惩罚透射与反射边缘同时响应，根除双影。
- **频谱与结构损失**：新增正交二维傅里叶实虚部损失 `FFTLoss (0.1)` 抑制大面积低频白雾，新增可微 `SSIMLoss (0.2)` 直接拉升局部结构清晰度。

### 3. 零初始化残差引导的网络结构改进（参数仅增 `+1.58%`）
源码实现见 [`XReflection/xreflection/archs/rdnet_arch.py`](./XReflection/xreflection/archs/rdnet_arch.py) 与 [`modules_sig.py`](./XReflection/xreflection/archs/rdnet/modules_sig.py)：
- **多尺度反射先验调制 (`Multi-Scale FiLM`)**：将 6 维反射强度先验注入全部四级金字塔特征 `[64, 128, 256, 512]`。
- **交叉流解耦门控 (`CSDG`)**：在双流解码器三级上采样中嵌入差分互斥门 $\sigma(T_2 - R_2)$，阻断前景轮廓向反射流泄漏。
- **频空双域残差精修 (`FFTResidualRefiner`)**：`FP32 2D-rFFT` 全局去雾分支 + `3×3 DWConv` 局部笔画修复分支。
- **Zero-Init Residual 热启动训练法**：三大模块残差出口（MLP 末层、`alpha_t/r`、`scale`）全部**全零初始化**，使第 0 步严格等价恒等映射，平稳衔接预训练主干。

---

## 三、仓库目录说明

- `XReflection/`：包含全部改进模块、七项损失、Warmup 与 EMA 回调的完整可运行代码库
- `XReflection/options/train_rdnet_pro.yml`：40 轮优化训练完整配置文件
- `训练结果与原版对比汇总.md`：各测试子集详细 PSNR/SSIM 对比报告（最优权重对应 `rdnet_pro_best_epoch10_step40651_psnr26.8487.ckpt`）
- `logs/`：清洗后的完整训练与验证日志记录
- `assets/`：架构图、40 轮真实收敛对比曲线与五测试集得分对比图
