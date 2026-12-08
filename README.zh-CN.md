# 面向 16 类 EMNIST 的时分复用光电神经网络

本仓库为下列论文的配套代码：

> **Optoelectronic hybrid computing from handwritten digits to binary based on time-division multiplexed neural networks**
> Licheng Guo
> *Optics and Lasers in Engineering*，第 208 卷，文章号 110178（2027）
> DOI：[10.1016/j.optlaseng.2026.110178](https://doi.org/10.1016/j.optlaseng.2026.110178)

[English README](README.md)

## 概述

仓库在同一套“比特接口”下对比一种光电架构与若干纯光学与电子基线，从而把**光学前端**的贡献与**其后分类器**的贡献分离开。

一个手写十六进制字符（`0`-`9`、`A`-`F`）被展开成若干比特通道。在光电方案中，每个通道先乘上一个可学习的二值振幅掩模，经自由空间传播、再乘上可学习相位分布，最后由探测器读取。由于判决是**逐比特**做出的，一种系统级纠错码——汉明码 Hamming(7,4)——可以在检测**之后**叠加使用：三个校验位足以定位并翻转单个错误比特。

## 目录结构

```
.
├── dataset/EMNIST/{0..9,A..F}/      # 72,000 张 PNG，每类 4,500 张
├── TDM-DOENN/                       # 光电方案，单层相位板，4 比特原始编码
├── TDM-DOENN_with_Hamming_Check_Mechanism/   # 相同光学结构 + Hamming(7,4)
├── TDM-DNN_with_Hamming_Check_Mechanism/     # 纯光学，三层相位板
├── TDM-MLP_with_Hamming_Check_Mechanism/     # 电子基线，单隐层
├── TDM-CNN_with_Hamming_Check_Mechanism/     # 电子基线，四段卷积
├── scripts/verify_dataset.py        # 数据集完整性校验
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

每个变体目录都是自包含的，结构一致：

```
<变体>/
├── main.py                                    # 超参数与两阶段训练调度
├── train.py                                   # 数据集、比特编码、训练与评估循环
├── model/<Model>.py                           # 网络定义
├── model_pth/bestmodel.pth                    # 保存的权重（state_dict）
├── visualizations/                            # 绘图脚本与已渲染的图
└── classification_performance_statistics/     # 位级准确率与错误分布统计
```

## 变体一览

| 目录 | 类型 | 编码 | 输入 | 轮数 | 学习率（余弦退火，起始 → 终止） | 批大小（训练 / 测试） |
| --- | --- | --- | --- | --- | --- | --- |
| `TDM-DOENN` | 光电混合，单层相位板 | 4 比特原始 | 200x200 | 10 + 20 | 0.01 → 1e-4，随后 0.005 → 5e-5 | 256 / 400 |
| `TDM-DOENN_with_Hamming` | 光电混合，单层相位板 | Hamming(7,4) | 200x200 | 10 + 20 | 0.01 → 1e-4，随后 0.005 → 5e-5 | 256 / 700 |
| `TDM-DNN_with_Hamming` | 纯光学，三层相位板 | Hamming(7,4) | 200x200 | 30 | 0.01 → 1e-4 | 128 / 700 |
| `TDM-MLP_with_Hamming` | 电子 MLP | Hamming(7,4) | 100x100 | 30 | 0.01 → 5e-5 | 256 / 700 |
| `TDM-CNN_with_Hamming` | 电子 CNN | Hamming(7,4) | 200x200 | 30 | 0.005 → 1e-5 | 256 / 700 |

两个 TDM-DOENN 变体分两阶段训练、每阶段各自退火一次：前一段
对应掩模与相位阶段，后一段对应全连接层阶段。其余变体在 30 轮内只退火一次。

## 光学模型

光学变体共用同一个角谱传播器：先变换到空间频率域，乘上自由空间传递函数，再变换回来。

```
u_out = IFFT( FFT(u_in) * exp(j k z sqrt(1 - (lambda fx)^2 - (lambda fy)^2)) )
```

其中 k = 2*pi/lambda。全仓库使用的物理参数如下：

| 符号 | 取值 | 含义 |
| --- | --- | --- |
| N | 200（MLP 为 100） | 网格尺寸 |
| pixel_size | 8e-6 m | 像素间距 |
| distance | 1e-2 m | 相邻平面间的传播距离 |
| wavelength | 656e-9 m | 照明波长 |
| num_bits | 4 或 7 | 每个字符的比特通道数 |

振幅掩模由随机 logit 参数化，经 sigmoid 后与 0.5 比较完成二值化；梯度用直通估计（straight-through estimator）传递：`binary.detach() - prob.detach() + prob`。

光学方案有两种拓扑：

* **TDM-DOENN**——单层衍射相位板。训练分为两阶段：前 10 轮联合学习掩模与相位，探测到的强度经 4 倍平均池化与 sigmoid 激活后，由一个全连接层完成分类。后 20 轮再换上更大的全连接层、冻结掩模与相位，单独训练该层。
* **TDM-DNN**——三层级联相位板，不设全连接层。把焦面上两个探测窗口的能量求和得到两个强度值，直接作为 logits。损失函数额外加入能量效率项（落在正确探测器的能量占总能量的比例）与相位分布的总变差平滑项。

两个电子基线保留完全相同的比特接口和相同的可学习掩模，只是把光传播换成一个小型 MLP（12 个隐单元）或四段 CNN。

## 数据集

`dataset/EMNIST` 是一个**冻结的** 16 类快照：每类 4,500 张 PNG，尺寸 28x28，共 72,000 张（约 29 MB）。数据随仓库一起提交，因此复现论文数值无需任何下载步骤。来源、构成与固有限制见 [dataset/README.md](dataset/README.md)。

随时可校验数据完整性：

```bash
python scripts/verify_dataset.py
```

训练代码按“各自变体目录的上一级”定位数据，即 `../dataset/EMNIST`，请勿改动目录结构。

## 快速开始

```bash
# 1. 环境（此处为 CUDA 12.8 轮子；纯 CPU 也可运行，但更慢）
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128

# 2. 确认数据快照
python scripts/verify_dataset.py

# 3. 训练某个变体（写出 <变体>/model_pth/bestmodel.pth）
cd TDM-DOENN
python main.py
```

要复现某个已训练变体的统计与图，在仓库根目录运行它的脚本即可——脚本自行解析路径，并且会加载 `model_pth/bestmodel.pth`，因此必须先训练：

```bash
python TDM-DOENN/classification_performance_statistics/bit-level_accuracies_and_error_distribution_pattern.py
python TDM-DOENN/visualizations/masks_visualization.py
python TDM-DOENN/visualizations/phase_distribution_visualization.py
```

每个变体都有对应的三条命令；其中 `TDM-DNN_with_Hamming_Check_Mechanism` 的文件名是复数的 `phase_distributions_visualization.py`，而 CNN 与 MLP 基线没有相位分布，因此没有 `phase_*` 脚本。

## 已报告结果

下列数值取自本仓库配套论文。测试集为 72,000 张图像按类分层的 20% 留出，即 14,400 个十六进制字符。

整字符准确率——只有该字符的全部比特都正确才算对（汉明变体为纠错后的结果）：

| 变体 | 纠错前 | 纠错后 |
| --- | --- | --- |
| TDM-DOENN（4 比特原始） | 84.29% | - |
| TDM-DOENN + Hamming(7,4) | 84.66% | 91.97% |
| TDM-DNN + Hamming(7,4) | 54.82% | 70.60% |
| TDM-MLP + Hamming(7,4) | 76.57% | 86.10% |
| TDM-CNN + Hamming(7,4) | 90.15% | 95.58% |

位级准确率：

| 变体 | Bit 3 | Bit 2 | Bit 1 | Bit 0 |
| --- | --- | --- | --- | --- |
| TDM-DOENN（4 比特原始） | 95.19% | 94.67% | 94.64% | 94.67% |
| TDM-DOENN + Hamming，纠错前 | 95.23% | 94.72% | 94.65% | 95.04% |
| TDM-DOENN + Hamming，纠错后 | 95.84% | 95.81% | 96.15% | 95.99% |
| TDM-DNN + Hamming，纠错前 | 86.59% | 83.52% | 86.75% | 78.85% |
| TDM-DNN + Hamming，纠错后 | 86.46% | 84.14% | 87.66% | 83.51% |
| TDM-MLP + Hamming，纠错前 | 91.85% | 91.65% | 92.06% | 91.70% |
| TDM-MLP + Hamming，纠错后 | 93.19% | 92.83% | 93.22% | 92.65% |
| TDM-CNN + Hamming，纠错前 | 96.69% | 96.26% | 97.47% | 96.93% |
| TDM-CNN + Hamming，纠错后 | 97.66% | 97.49% | 98.15% | 97.68% |

每个测试字符的错误位分布（错 0、1、2、3、4 比特各占多少，纠错前与纠错后）见论文。Hamming(7,4) 的作用正是把大部分“错 1 比特”的字符
转为完全正确，从而抬高整字符准确率。

## 引用

若使用本代码，请引用上述论文；引用元数据见 [CITATION.cff](CITATION.cff)。

```
Guo, L. (2027). Optoelectronic hybrid computing from handwritten digits to binary
based on time-division multiplexed neural networks. Optics and Lasers in Engineering,
208, 110178. https://doi.org/10.1016/j.optlaseng.2026.110178
```

## 许可证

源代码采用 [MIT License](LICENSE)。手写字符图像源自 EMNIST / NIST SD 19，适用其上游条款，详见 [dataset/README.md](dataset/README.md)。
