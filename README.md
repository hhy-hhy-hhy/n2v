# n2v
Self-supervised image denoising using Noise2Void with U-Net. Achieves 19.10 dB PSNR on Set14 flowers.png.
# Noise2Void 自监督图像去噪

## 项目简介
基于 Noise2Void 的自监督图像去噪实现，使用 U-Net 架构，仅需单张噪声图像即可训练，无需干净参考图像。

## 实验结果
在 Set14 flowers.png 上的测试结果：

| σ | PSNR (dB) | SSIM |
|---|-----------|------|
| 15 | 19.10 | 0.6651 |
| 25 | 18.85 | 0.6326 |
| 35 | 18.48 | 0.5916 |

## 结果展示
![去噪结果](compare_sigma25.png)

## 环境要求
- Python 3.8+
- PyTorch
- scikit-image
- matplotlib
- numpy
- tqdm

## 安装与运行
```bash
# 安装依赖
pip install torch torchvision scikit-image matplotlib numpy tqdm

# 运行训练和测试
python noise2void.py
