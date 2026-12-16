import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import dnnlib


# ----------------------------------------------------------------------------
# 封装指定目录下数据集

class ImageFolderRecursive(Dataset):
    def __init__(self, root):
        self.files = []     # 用于存储文件路径
        for root_dir, _, filenames in os.walk(root):
            for fname in filenames:
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.files.append(os.path.join(root_dir, fname))

        self.transform = transforms.ToTensor()  # 转换为tensor会自动将uint8数据类型归一化到[0,1]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        x = self.transform(img) * 255.0  # [0,255]，和 EDM2 pipeline 对齐
        return x


# ====== 主统计逻辑 ======
def compute_mean_std(
        data_root="data",
        batch_size=256,
        num_workers=4,
        device="cuda"
):
    dataset = ImageFolderRecursive(data_root)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    encoder = dnnlib.util.construct_class_by_name(class_name='training.encoders.StandardRGBEncoder')

    # 建议使用双精度防止大样本下的精度丢失
    mean = torch.tensor(0.0, dtype=torch.float64, device=device)
    m2 = torch.tensor(0.0, dtype=torch.float64, device=device)
    n_pixels = torch.tensor(0.0, dtype=torch.float64, device=device)    # 用 float64 存数量防止溢出

    for x in loader:
        x = x.to(device)
        with torch.no_grad():
            latents = encoder.encode_latents(x)  # 假设输出是 [B, C, H, W]

        # 转换为 float64 进行统计运算
        d_x = latents.reshape(-1).to(torch.float64)

        batch_n = d_x.numel()
        batch_mean = d_x.mean()
        # 直接计算平方差之和，更稳定
        batch_m2 = torch.sum((d_x - batch_mean) ** 2)

        delta = batch_mean - mean
        total_n = n_pixels + batch_n

        # 更新全局均值
        mean += delta * (batch_n / total_n)
        # 更新全局平方差和 (Chan's formula)
        m2 += batch_m2 + (delta ** 2) * n_pixels * batch_n / total_n

        n_pixels = total_n

    final_var = m2 / n_pixels
    final_std = torch.sqrt(final_var)

    print("==== Encoded data statistics ====")
    print(f"Mean: {mean.cpu().numpy()}")
    print(f"Std: {final_std.cpu().numpy()}")

    return mean, final_std


if __name__ == "__main__":
    compute_mean_std(
        data_root=f'datasets/cifar-10',
        batch_size=256,
        num_workers=8,
        device="cuda"
    )
