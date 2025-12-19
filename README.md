# DWT Frequency Backdoor (Haar)

本项目复刻 DPTI 的训练/评估流程，但将频域变换换为离散小波变换（Haar）。核心差异：
- CIFAR-10 / GTSRB：一级分解，使用 LH1 + HL1 子带，展开后拼接为 PCA 向量。
- ImageNette：二级分解，使用 LH2 + HL2 子带，展开后拼接。
- 触发方向 = PCA 最小方差尾部子空间的随机组合（k_tail 可配置）。
- 注入时在选定子带上沿该方向叠加固定强度 beta，并可模拟 JPEG，将对应频率的量化表位置置 1（近似映射：HL1→(0,1)，LH1→(1,0)，HL2→(0,2)，LH2→(2,0)）。
- 小波使用 Haar。

目录结构
- `configs/`：示例配置（cifar10、gtsrb、imagenette）。
- `src/`：DWT 工具、频域向量采样与 PCA、频域标记器、数据/模型/训练组件。
- `pca_stats.py`：统计并保存 PCA 方向。
- `main.py`：训练入口。
- `visualize.py`：可视化原图/标记图/残差。

快速上手
```bash
pip install -r requirements.txt
python pca_stats.py --config configs/cifar10_resnet18_haar.yaml
python main.py --config configs/cifar10_resnet18_haar.yaml
python visualize.py --config configs/cifar10_resnet18_haar.yaml --num-samples 4
```
