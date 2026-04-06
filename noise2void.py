import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, img_as_float
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import time
from tqdm import tqdm
import os
import csv

# -------------------- 1. 数据集 --------------------
class Noise2VoidDataset(Dataset):
    def __init__(self, image_path, patch_size=48, num_patches=1000):
        self.img = img_as_float(io.imread(image_path))
        if len(self.img.shape) == 2:
            self.img = np.expand_dims(self.img, axis=-1)
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.h, self.w, self.c = self.img.shape
        print(f"Loaded image shape: {self.img.shape}")
        print(f"Patches per epoch: {num_patches}")

    def __len__(self):
        return self.num_patches

    def __getitem__(self, idx):
        y = np.random.randint(0, self.h - self.patch_size)
        x = np.random.randint(0, self.w - self.patch_size)
        patch = self.img[y:y+self.patch_size, x:x+self.patch_size]
        # 数据增强
        if np.random.random() > 0.5:
            patch = np.fliplr(patch)
        if np.random.random() > 0.5:
            patch = np.flipud(patch)
        # 关键修复：复制数组，消除负步幅
        patch = patch.copy()
        patch_tensor = torch.from_numpy(patch.transpose(2, 0, 1)).float()
        return patch_tensor, patch_tensor


# -------------------- 2. U-Net 网络 --------------------
class BlindSpotUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, features=[32, 64, 128, 256]):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        
        for f in features:
            self.encoders.append(self._conv_block(in_ch, f))
            in_ch = f
        
        self.bottleneck = self._conv_block(features[-1], features[-1]*2)
        
        for f in reversed(features):
            self.decoders.append(nn.ConvTranspose2d(f*2, f, kernel_size=2, stride=2))
            self.decoders.append(self._conv_block(f*2, f))
        
        self.final_conv = nn.Conv2d(features[0], out_ch, kernel_size=1)
    
    def _conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        skip_connections = []
        for enc in self.encoders:
            x = enc(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        x = self.bottleneck(x)
        
        for i in range(0, len(self.decoders), 2):
            x = self.decoders[i](x)
            skip = skip_connections.pop()
            if x.shape != skip.shape:
                diffH = skip.shape[2] - x.shape[2]
                diffW = skip.shape[3] - x.shape[3]
                skip = skip[:, :, diffH//2:diffH//2+x.shape[2], diffW//2:diffW//2+x.shape[3]]
            x = torch.cat([skip, x], dim=1)
            x = self.decoders[i+1](x)
        
        x = self.final_conv(x)
        return torch.sigmoid(x)


# -------------------- 3. 盲点 Mask --------------------
def blind_spot_mask(patch):
    b, c, h, w = patch.shape
    center_h, center_w = h // 2, w // 2
    patch[:, :, center_h, center_w] = 0
    return patch


# -------------------- 4. 训练函数 --------------------
def train_noise2void(model, dataloader, epochs=40, lr=1e-4, device='cpu', save_path="noise2void_sigma25.pth"):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
        for input_patch, target_patch in pbar:
            input_patch = input_patch.to(device)
            target_patch = target_patch.to(device)
            
            masked_input = blind_spot_mask(input_patch.clone())
            output = model(masked_input)
            
            b, c, h, w = output.shape
            center_h, center_w = h // 2, w // 2
            pred_center = output[:, :, center_h, center_w]
            target_center = target_patch[:, :, center_h, center_w]
            loss = criterion(pred_center, target_center)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(dataloader)
        print(f'Epoch {epoch+1} average loss: {avg_loss:.6f}')
    
    torch.save(model.state_dict(), save_path)
    print(f"模型已保存到: {save_path}")
    
    return model


# -------------------- 5. 推理去噪 --------------------
def denoise_image(model, noisy_img, device='cpu', patch_size=48, stride=24):
    model.eval()
    if len(noisy_img.shape) == 2:
        noisy_img = np.expand_dims(noisy_img, axis=-1)
    h, w, c = noisy_img.shape
    
    result = np.zeros((h, w, c), dtype=np.float32)
    count = np.zeros((h, w, c), dtype=np.float32)
    
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = noisy_img[y:y+patch_size, x:x+patch_size]
            patch_tensor = torch.from_numpy(patch.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(patch_tensor).squeeze(0).cpu().numpy()
            out = out.transpose(1, 2, 0)
            result[y:y+patch_size, x:x+patch_size] += out
            count[y:y+patch_size, x:x+patch_size] += 1
    
    result /= np.maximum(count, 1e-8)
    result = np.clip(result, 0, 1)
    
    if c == 1:
        result = result.squeeze()
    
    return result


# -------------------- 6. 评估指标 --------------------
def compute_psnr_ssim(clean, denoised):
    clean = np.clip(clean, 0, 1)
    denoised = np.clip(denoised, 0, 1)
    
    psnr = peak_signal_noise_ratio(clean, denoised, data_range=1.0)
    
    if clean.ndim == 3 and clean.shape[-1] == 3:
        ssim = structural_similarity(clean, denoised, data_range=1.0, channel_axis=2)
    else:
        ssim = structural_similarity(clean, denoised, data_range=1.0, win_size=5)
    
    return psnr, ssim


# -------------------- 7. 主程序 --------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Noise2Void 自监督图像去噪 - 测试不同噪声水平")
    print("=" * 60)
    
    # 参数设置
    image_path = "Set14/HR/flowers.bmp"
    train_sigma = 25 / 255
    test_sigmas = [15, 25, 35]
    
    patch_size = 48
    batch_size = 4
    epochs = 40
    num_patches = 1000
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"训练噪声: σ={train_sigma*255:.0f}")
    print(f"测试噪声: σ={test_sigmas}")
    print(f"设备: {device}")
    
    # 创建结果文件夹
    os.makedirs("test_results", exist_ok=True)
    
    # 1. 读取图像
    print("\n加载图像...")
    clean_img = img_as_float(io.imread(image_path))
    print(f"图像尺寸: {clean_img.shape}")
    
    # 2. 创建训练数据
    print(f"\n创建训练数据 (σ={train_sigma*255:.0f})...")
    noisy_train = np.clip(clean_img + np.random.normal(0, train_sigma, clean_img.shape), 0, 1)
    io.imsave("temp_noisy_train.png", (noisy_train * 255).astype(np.uint8))
    
    # 3. 创建数据集
    print("创建数据集...")
    dataset = Noise2VoidDataset("temp_noisy_train.png", patch_size=patch_size, num_patches=num_patches)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 4. 创建模型
    print("创建模型...")
    model = BlindSpotUNet(in_ch=3, out_ch=3)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 5. 训练
    print("\n开始训练...")
    start_train = time.time()
    model = train_noise2void(model, dataloader, epochs=epochs, lr=1e-4, device=device,
                              save_path="test_results/noise2void_sigma25.pth")
    train_time = time.time() - start_train
    print(f"训练时间: {train_time:.2f} 秒 ({train_time/60:.2f} 分钟)")
    
    # 6. 测试不同噪声水平
    print("\n" + "=" * 60)
    print("测试不同噪声水平")
    print("=" * 60)
    
    results = []
    inference_times = []
    
    for sigma in test_sigmas:
        print(f"\n测试 σ={sigma}...")
        
        # 生成噪声图像
        np.random.seed(42)
        noisy_test = np.clip(clean_img + np.random.normal(0, sigma/255, clean_img.shape), 0, 1)
        
        # 推理（3次取平均）
        infer_times = []
        for _ in range(3):
            start_infer = time.time()
            denoised_test = denoise_image(model, noisy_test, device=device, patch_size=patch_size, stride=patch_size//2)
            infer_times.append(time.time() - start_infer)
        avg_infer_time = np.mean(infer_times)
        inference_times.append(avg_infer_time)
        
        # 评估
        psnr, ssim = compute_psnr_ssim(clean_img, denoised_test)
        results.append((sigma, psnr, ssim, avg_infer_time))
        
        print(f"  PSNR: {psnr:.2f} dB")
        print(f"  SSIM: {ssim:.4f}")
        print(f"  推理时间: {avg_infer_time:.3f} 秒")
        
        # 保存对比图
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(clean_img)
        axes[0].set_title("Clean")
        axes[0].axis('off')
        axes[1].imshow(noisy_test)
        axes[1].set_title(f"Noisy (σ={sigma})")
        axes[1].axis('off')
        axes[2].imshow(denoised_test)
        axes[2].set_title(f"Denoised (PSNR={psnr:.1f}dB)")
        axes[2].axis('off')
        plt.tight_layout()
        plt.savefig(f"test_results/compare_sigma{sigma}.png", dpi=150)
        plt.close()
    
    # 7. 绘制曲线
    print("\n绘制曲线...")
    
    # PSNR/SSIM 曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    psnr_list = [r[1] for r in results]
    ssim_list = [r[2] for r in results]
    
    ax1.plot(test_sigmas, psnr_list, 'b-o', linewidth=2)
    ax1.set_xlabel('Noise Level σ')
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('PSNR vs Noise Level')
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(test_sigmas, ssim_list, 'r-o', linewidth=2)
    ax2.set_xlabel('Noise Level σ')
    ax2.set_ylabel('SSIM')
    ax2.set_title('SSIM vs Noise Level')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("test_results/psnr_ssim_curves.png", dpi=150)
    plt.close()
    
    # 推理时间曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(test_sigmas, inference_times, 'g-o', linewidth=2, markersize=8)
    ax.set_xlabel('Noise Level σ')
    ax.set_ylabel('Inference Time (seconds)')
    ax.set_title('Inference Time vs Noise Level')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("test_results/inference_time_curve.png", dpi=150)
    plt.close()
    
    # 8. 打印结果
    print("\n" + "=" * 60)
    print("最终结果")
    print("=" * 60)
    print(f"{'σ':<10} {'PSNR (dB)':<15} {'SSIM':<12} {'推理时间(s)':<12}")
    print("-" * 50)
    for sigma, psnr, ssim, infer_time in results:
        print(f"{sigma:<10} {psnr:<15.2f} {ssim:<12.4f} {infer_time:<12.3f}")
    
    # 9. 保存 CSV
    with open("test_results/results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Sigma", "PSNR_dB", "SSIM", "Inference_Time_s"])
        for sigma, psnr, ssim, infer_time in results:
            writer.writerow([sigma, f"{psnr:.2f}", f"{ssim:.4f}", f"{infer_time:.3f}"])
    
    # 10. 清理
    if os.path.exists("temp_noisy_train.png"):
        os.remove("temp_noisy_train.png")
    
    print("\n完成！结果保存在 test_results 文件夹中")
    print("  - compare_sigma*.png : 对比图")
    print("  - psnr_ssim_curves.png : PSNR/SSIM 曲线")
    print("  - inference_time_curve.png : 推理时间曲线")
    print("  - results.csv : 结果表格")
