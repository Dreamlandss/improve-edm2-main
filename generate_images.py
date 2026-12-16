# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Generate random images using the given model."""

import os
import re
import warnings
import click
import tqdm
import pickle
import numpy as np
import torch
import PIL.Image
import dnnlib
from torch_utils import distributed as dist

warnings.filterwarnings('ignore', '`resume_download` is deprecated')
warnings.filterwarnings('ignore', 'You are using `torch.load` with `weights_only=False`')
warnings.filterwarnings('ignore', '1Torch was not compiled with flash attention')

# ----------------------------------------------------------------------------
# Configuration presets.
# 预训练模型，在ImageNet-512/64上训练的无条件/有条件EDM2模型
# 既可以使用无分类器引导也可以使用自引导。但是注意此用于引导的模型与主模型是分开训练的并不是集成于同一个神经网络之上

model_root = 'https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions'

config_presets = {
    'edm2-img512-xs-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xs-2147483-0.135.pkl'),  # fid = 3.53
    'edm2-img512-xs-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xs-2147483-0.200.pkl'),  # fd_dinov2 = 103.39
    'edm2-img512-s-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-s-2147483-0.130.pkl'),  # fid = 2.56
    'edm2-img512-s-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-s-2147483-0.190.pkl'),  # fd_dinov2 = 68.64
    'edm2-img512-m-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-m-2147483-0.100.pkl'),  # fid = 2.25
    'edm2-img512-m-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-m-2147483-0.155.pkl'),  # fd_dinov2 = 58.44
    'edm2-img512-l-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-l-1879048-0.085.pkl'),  # fid = 2.06
    'edm2-img512-l-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-l-1879048-0.155.pkl'),  # fd_dinov2 = 52.25
    'edm2-img512-xl-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xl-1342177-0.085.pkl'),  # fid = 1.96
    'edm2-img512-xl-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xl-1342177-0.155.pkl'),  # fd_dinov2 = 45.96
    'edm2-img512-xxl-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xxl-0939524-0.070.pkl'),  # fid = 1.91
    'edm2-img512-xxl-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xxl-0939524-0.150.pkl'),  # fd_dinov2 = 42.84
    'edm2-img64-s-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img64-s-1073741-0.075.pkl'),  # fid = 1.58
    'edm2-img64-m-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img64-m-2147483-0.060.pkl'),  # fid = 1.43
    'edm2-img64-l-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img64-l-1073741-0.040.pkl'),  # fid = 1.33
    'edm2-img64-xl-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img64-xl-0671088-0.040.pkl'),  # fid = 1.33
    'edm2-img512-xs-guid-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xs-2147483-0.045.pkl',
                                               gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.045.pkl',
                                               guidance=1.40),  # fid = 2.91
    'edm2-img512-xs-guid-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xs-2147483-0.150.pkl',
                                                gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.150.pkl',
                                                guidance=1.70),  # fd_dinov2 = 79.94
    'edm2-img512-s-guid-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-s-2147483-0.025.pkl',
                                              gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.025.pkl',
                                              guidance=1.40),  # fid = 2.23
    'edm2-img512-s-guid-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-s-2147483-0.085.pkl',
                                               gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.085.pkl',
                                               guidance=1.90),  # fd_dinov2 = 52.32
    'edm2-img512-m-guid-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-m-2147483-0.030.pkl',
                                              gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.030.pkl',
                                              guidance=1.20),  # fid = 2.01
    'edm2-img512-m-guid-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-m-2147483-0.015.pkl',
                                               gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.015.pkl',
                                               guidance=2.00),  # fd_dinov2 = 41.98
    'edm2-img512-l-guid-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-l-1879048-0.015.pkl',
                                              gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.015.pkl',
                                              guidance=1.20),  # fid = 1.88
    'edm2-img512-l-guid-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-l-1879048-0.035.pkl',
                                               gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.035.pkl',
                                               guidance=1.70),  # fd_dinov2 = 38.20
    'edm2-img512-xl-guid-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xl-1342177-0.020.pkl',
                                               gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.020.pkl',
                                               guidance=1.20),  # fid = 1.85
    'edm2-img512-xl-guid-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xl-1342177-0.030.pkl',
                                                gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.030.pkl',
                                                guidance=1.70),  # fd_dinov2 = 35.67
    'edm2-img512-xxl-guid-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xxl-0939524-0.015.pkl',
                                                gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.015.pkl',
                                                guidance=1.20),  # fid = 1.81
    'edm2-img512-xxl-guid-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xxl-0939524-0.015.pkl',
                                                 gnet=f'{model_root}/edm2-img512-xs-uncond-2147483-0.015.pkl',
                                                 guidance=1.70),  # fd_dinov2 = 33.09
    'edm2-img512-s-autog-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-s-2147483-0.070.pkl',
                                               gnet=f'{model_root}/edm2-img512-xs-0134217-0.125.pkl', guidance=2.10),
    # fid = 1.34
    'edm2-img512-s-autog-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-s-2147483-0.120.pkl',
                                                gnet=f'{model_root}/edm2-img512-xs-0134217-0.165.pkl', guidance=2.45),
    # fd_dinov2 = 36.67
    'edm2-img512-xxl-autog-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xxl-0939524-0.075.pkl',
                                                 gnet=f'{model_root}/edm2-img512-m-0268435-0.155.pkl', guidance=2.05),
    # fid = 1.25
    'edm2-img512-xxl-autog-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-xxl-0939524-0.130.pkl',
                                                  gnet=f'{model_root}/edm2-img512-m-0268435-0.205.pkl', guidance=2.30),
    # fd_dinov2 = 24.18
    'edm2-img512-s-uncond-autog-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-s-uncond-2147483-0.070.pkl',
                                                      gnet=f'{model_root}/edm2-img512-xs-uncond-0134217-0.110.pkl',
                                                      guidance=2.85),  # fid = 3.86
    'edm2-img512-s-uncond-autog-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img512-s-uncond-2147483-0.090.pkl',
                                                       gnet=f'{model_root}/edm2-img512-xs-uncond-0134217-0.125.pkl',
                                                       guidance=2.90),  # fd_dinov2 = 90.39
    'edm2-img64-s-autog-fid': dnnlib.EasyDict(net=f'{model_root}/edm2-img64-s-1073741-0.045.pkl',
                                              gnet=f'{model_root}/edm2-img64-xs-0134217-0.110.pkl', guidance=1.70),
    # fid = 1.01
    'edm2-img64-s-autog-dino': dnnlib.EasyDict(net=f'{model_root}/edm2-img64-s-1073741-0.105.pkl',
                                               gnet=f'{model_root}/edm2-img64-xs-0134217-0.175.pkl', guidance=2.20),
    # fd_dinov2 = 31.85

    # our model
    'edm2-cifar10-s': dnnlib.EasyDict(net=f'training-runs/00005-edm2-cifar10-s/network-snapshot-062914.pkl'),
    # 18：(200M)*FID=       fd_dinov2=             (150M)FID=6.10541   fd_dinov2=428.183     (120M)FID=5.90378   fd_dinov2=423.259      (90M)FID=5.60801   fd_dinov2=331.043     (60M)FID=6.05057   fd_dinov2=461.852    (40M)FID=   fd_dinov2=                  (30M)FID=   fd_dinov2=
    'edm2-cifar10-l': dnnlib.EasyDict(net=f'training-runs/00008-edm2-cifar10-xl/network-snapshot-062914.pkl'),
    # 18：(200M)FID=6.3213   fd_dinov2=343.485     (150M)FID=5.88759   fd_dinov2=338.108     (120M)FID=5.60801   fd_dinov2=331.043      (90M)FID=5.20632   fd_dinov2=329.331     ***(60M)FID=4.75391   fd_dinov2=337.284    ***(40M)FID=4.54711   fd_dinov2=356.679    (35M)FID=4.5459   fd_dinov2=367.311    (30M)FID=4.6566   fd_dinov2=382.555
    # 18; lr=0.004:                                          (45M)FID=5.45306   fd_dinov2=422.15     (55M)FID=5.36278   fd_dinov2=402.536     (65M)FID=5.38484   fd_dinov2=390.982     (70M)FID=5.38137   fd_dinov2=385.965     (75M)FID=5.37586   fd_dinov2=382.641     (100M)FID=5.54148   fd_dinov2=370.934
    # 18; lr=0.006: (35M)FID=4.2676    fd_dinov2=344.925     (40M)FID=4.31833   fd_dinov2=337.077    (45M)FID=4.40654   fd_dinov2=332.29      (50M)FID=4.50718    fd_dinov2=327.881
    'edm2-cifar10-xl': dnnlib.EasyDict(net=f'training-runs/000010-edm2-cifar10-xl/network-snapshot-062914.pkl'),
    # 18：(200M)FID=7.00542   fd_dinov2=316.727    (150M)FID=6.4397   fd_dinov2=311.111      (120M)FID=6.00022   fd_dinov2=301.633      (90M)FID=5.60801   fd_dinov2=331.043     (60M)FID=4.82612   fd_dinov2=302.937    (40M)FID=4.29494   fd_dinov2=382.555    **(35M)FID=4.1874   fd_dinov2=324.503    (30M)FID=4.12232   fd_dinov2=336.811    (10M)FID=11.7104   fd_dinov2=731.967
    'edm2-cifar10-l-center8': dnnlib.EasyDict(net=f'training-runs/00000-improve-edm2-cifar10-8/network-snapshot-062914.pkl'),
    # 18：(200M)FID=6.21916   fd_dinov2=340.66     (150M)FID=5.8506   fd_dinov2=337.429      (120M)FID=5.43486   fd_dinov2=327.424      (90M)FID=5.08909   fd_dinov2=326.107     ***(60M)FID=4.60524   fd_dinov2=329.06     ***(40M)FID=4.31901   fd_dinov2=343.969      **(35M)FID=4.25624   fd_dinov2=351.125     (30M)FID=4.26496   fd_dinov2=363.827    (10M)FID=10.9905   fd_dinov2=708.439
    # 18; lr=0.004：(35M)FID=5.41389   fd_dinov2=424.448     (55M)FID=5.31097   fd_dinov2=406.607
    # 18; lr=0.006：(35M)FID=4.38675   fd_dinov2=338.343     (45M)FID=4.56021   fd_dinov2=343.997
    # 18; lr=0.004:                                         (45M)FID=5.46763   fd_dinov2=428.365     (55M)FID=5.35854   fd_dinov2=408.918     (65M)FID=5.33157   fd_dinov2=398.481     (70M)FID=5.31913   fd_dinov2=393.769     (75M)FID=5.34973   fd_dinov2=390.412     (100M)FID=5.5582   fd_dinov2=378.917
    # 18; lr=0.006: (35M)FID=4.38771   fd_dinov2=355.07     (40M)FID=4.43474   fd_dinov2=348.599     (45M)FID=4.56043   fd_dinov2=343.97      (50M)FID=4.62284    fd_dinov2=339.827
    'edm2-cifar10-l-center8-16': dnnlib.EasyDict(net=f'training-runs/00000-improve-edm2-cifar10-8/network-snapshot-062914.pkl'),
    # 18; lr=0.004:                                          (45M)FID=5.50216   fd_dinov2=430.329    (55M)FID=5.35096   fd_dinov2=411.137     (65M)FID=5.30263   fd_dinov2=397.063     (70M)FID=5.30835   fd_dinov2=392.573     (75M)FID=5.32518   fd_dinov2=389.236     (100M)FID=5.46583   fd_dinov2=377.46
    # 18; lr=0.006: (35M)FID=4.38547   fd_dinov2=358.692     (40M)FID=4.4205   fd_dinov2=349.759     (45M)FID=4.48644   fd_dinov2=344.474     (50M)FID=4.5486    fd_dinov2=340.102
    'edm2-cifar10-l-elementwise': dnnlib.EasyDict(net=f'training-runs/00000-improve-edm2-cifar10-elementwise/network-snapshot-062914.pkl'),
    # 18：(60M)FID=4.7841   fd_dinov2=298.162     (30M)FID=3.91951   fd_dinov2=321.063
    # 18; lr=0.006: (35M)FID=4.23379   fd_dinov2=342.273     (40M)FID=4.2961   fd_dinov2=335.198     (45M)FID=4.3702   fd_dinov2=329.438
    'edm2-cifar10-xxl': dnnlib.EasyDict(net=f'training-runs/00000-edm2-cifar10-xxl/network-snapshot-062914.pkl'),
    # 18：                                         (60M)FID=7.0716   fd_dinov2=350.477     (30M)FID=   fd_dinov2=
    'edm2-cifar10-xxl-attention-only16': dnnlib.EasyDict(net=f'training-runs/00000-edm2-cifar10-xxl-attention-only16/network-snapshot-0062914.pkl'),
    # 18：                                         (60M)FID=6.98637   fd_dinov2=363.569    (40M)FID=6.02776   fd_dinov2=368.787    (35M)FID=5.76504   fd_dinov2=373.253    (20M)FID=9.49275   fd_dinov2=370.887
    'edm2-cifar10-xxl-attention-only16-noxflip': dnnlib.EasyDict(net=f'training-runs/00000-edm2-cifar10-xxl-attention-only16/network-snapshot-0062914.pkl'),
    # 18：(200M)FID=9.49275   fd_dinov2=370.887    (60M)FID=6.90158  fd_dinov2=362.982     (40M)FID=6.03154   fd_dinov2=370.392    (35M)FID=   fd_dinov2=    (20M)FID=   fd_dinov2=

    'edm2-cifar10-s-uncond': dnnlib.EasyDict(net=f'training-runs/00005-edm2-cifar10-s/network-snapshot- 157286.pkl',
                                             gnet=f'training-runs/00004-edm2-cifar10-s/network-snapshot- 041943.pkl', guidance=1.70),
    # 1.70&18：                                              (15M/4M)FID=3.754    fd_dinov2=283.827
    'edm2-cifar10-l-uncond': dnnlib.EasyDict(net=f'training-runs/00008-edm2-cifar10-xl/network-snapshot- 157286.pkl',
                                             gnet=f'training-runs/00009-edm2-cifar10-xl/network-snapshot- 041943.pkl', guidance=1.70),
    # 2.10&25：(20M/4M)FID=3.56597   fd_dinov2=301.192
    # 1.70&18：(20M/4M)FID=4.33934     fd_dinov2=311.029     (15M/4M)FID=4.00615   302.162
    'edm2-cifar10-xl-uncond': dnnlib.EasyDict(net=f'training-runs/000010-edm2-cifar10-xl/network-snapshot- 157286.pkl',
                                              gnet=f'training-runs/00009-edm2-cifar10-xl/network-snapshot- 041943.pkl', guidance=1.70),
    # 2.10&26：(20M/4M)FID=3.39769   fd_dinov2=265.114
    # 1.70&18：(20M/4M)FID=4.45791   fd_dinov2=276.706       (15M/4M)FID=3.99854     268.538
}


# ----------------------------------------------------------------------------
# EDM sampler from the paper
# "Elucidating the Design Space of Diffusion-Based Generative Models",
# extended to support classifier-free guidance.
# 使用的是Heun’s 2阶（梯形公式）
# TODO: 此位置可以尝试修改，对网络输出的原图进行裁剪，并尝试：1.不裁剪; 2.全程裁剪; 3.中期裁剪; 4.后期裁剪; 5.前期裁剪

def edm_sampler(
        net, noise, labels=None, gnet=None,
        num_steps=18, sigma_min=0.002, sigma_max=80, rho=7, guidance=1,
        S_churn=0, S_min=0, S_max=float('inf'), S_noise=1,
        dtype=torch.float32, randn_like=torch.randn_like,
):
    """
    ODE/SDE采样器
    Args:
        net: 主网络
        noise: 采样起始点的标准差σ
        labels: 条件信息
        gnet: 引导网络
        num_steps: 采样步数
        sigma_min: 采样区间[sigma_min, sigma_max], 需要在这个区间上进行离散化
        sigma_max: 采样区间[sigma_min, sigma_max], 需要在这个区间上进行离散化
        rho: 此处不采用均匀步长而是采用高噪声期间步长大，低噪声期间步长小，此参数用于计算时间步点
        guidance: 条件引导的强度
        S_churn: 用于控制SDE采样倒退的步长
        S_min: 用于控制何时进行SDE采样
        S_max: 用于控制何时进行SDE采样
        S_noise: 用于控制SDE采样时扰动核的强度
        dtype: 采样轨迹的存储精度
        randn_like:
    Returns: 轨迹终点t=0
    """

    # Guided denoiser.
    def denoise(x, t):
        """
        去噪器神经网络
        Args:
            x: 轨迹中某一点（y+n）
            t: 当前时间步
        Returns: 原图y
        """
        Dx = net(x, t, labels).to(dtype)  # 有条件模型
        if guidance == 1:  # 引导系数为1时不开启引导
            return Dx
        ref_Dx = gnet(x, t, labels).to(dtype)
        return ref_Dx.lerp(Dx, guidance)  # 无分类器引导：guidance * Dx + (1 - guidance) * ref_Dx

    # Time step discretization.时间步离散化（对采样区间离散化，前期（大t）步长大，后期（小t）步长小）
    step_indices = torch.arange(num_steps, dtype=dtype, device=noise.device)  # [0,..., num_steps-1]的tensor
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (
            sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat(
        [t_steps, torch.zeros_like(t_steps[:1])])  # t_N = 0; 其结果为[t_0,..., t_N] = [80,..., sigma_min, 0]

    # Main sampling loop. Heun’s 2阶（梯形公式）
    x_next = noise.to(dtype) * t_steps[0]  # N(0, I²) * σ = X0 ~ N(0, σ²I)
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):  # 0, ..., N-1
        x_cur = x_next

        # Increase noise temporarily.SDE随机采样
        if S_churn > 0 and S_min <= t_cur <= S_max:
            gamma = min(S_churn / num_steps, np.sqrt(2) - 1)
            t_hat = t_cur + gamma * t_cur
            x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_noise * randn_like(x_cur)
        else:
            # ODE采样
            t_hat = t_cur
            x_hat = x_cur

        # Euler step.
        d_cur = (x_hat - denoise(x_hat, t_hat)) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur

        # Apply 2nd order correction.
        if i < num_steps - 1:
            d_prime = (x_next - denoise(x_next, t_next)) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

    return x_next


# ----------------------------------------------------------------------------
# Wrapper for torch.Generator that allows specifying a different random seed for each sample in a minibatch
# torch.Generator的包装器，允许为小批量中的每个样本指定不同的随机种子

class StackedRandomGenerator:
    def __init__(self, device, seeds):
        super().__init__()
        self.generators = [torch.Generator(device).manual_seed(int(seed) % (1 << 32)) for seed in seeds]

    def randn(self, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randn(size[1:], generator=gen, **kwargs) for gen in self.generators])

    def randn_like(self, input):
        return self.randn(input.shape, dtype=input.dtype, layout=input.layout, device=input.device)

    def randint(self, *args, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randint(*args, size=size[1:], generator=gen, **kwargs) for gen in self.generators])


# ----------------------------------------------------------------------------
# Generate images for the given seeds in a distributed fashion.
# Returns an iterable that yields
# dnnlib.EasyDict(images, labels, noise, batch_idx, num_batches, indices, seeds)
# 以分布式方式为给定的种子生成图像。
# 返回一个可迭代对象，生成dnnlib.EasyDict (图像、标签、噪声、批次索引、批次数量、索引、种子)

def generate_images(
        net,  # Main network. Path, URL, or torch.nn.Module. 主模型data字典的URL，可以是网络路径，也可以是本地路径
        gnet=None,  # Guiding network. None = same as main network. 引导模型data字典的URL，可以是网络路径，也可以是本地路径
        encoder=None,  # Instance of training.encoders.Encoder. None = load from network pickle.
        outdir=None,  # Where to save the output images. None = do not save.
        subdirs=False,  # Create subdirectory for every 1000 seeds? 生成样本目录中每一1000张样本创建一个子目录
        seeds=range(16, 24),  # List of random seeds.[16,..., 23]
        class_idx=None,  # Class label. None = select randomly.
        max_batch_size=32,  # Maximum batch size for the diffusion model.扩散模型的最大批量大小
        encoder_batch_size=4,  # Maximum batch size for the encoder. None = default.编码器的最大批处理大小。None = 默认值。
        verbose=True,  # Enable status prints?
        device=torch.device('cuda'),  # Which compute device to use.
        sampler_fn=edm_sampler,  # Which sampler function to use.
        **sampler_kwargs,  # Additional arguments for the sampler function.
):
    # Rank 0 goes first.    # 将除0号进程之外的进程卡住，接下来仅由0号进程完成模型下载
    if dist.get_rank() != 0:
        torch.distributed.barrier()

    # Load main network.若其为字符串就是从NVIDIA官网下载
    if isinstance(net, str):
        if verbose:
            dist.print0(f'Loading main network from {net} ...')
        # dnnlib.util.open_url(net, ...)里的net参数可以是1.本地地址 2.网络地址等都可以获取.pkl文件句柄
        with dnnlib.util.open_url(net, verbose=(verbose and dist.get_rank() == 0)) as f:
            data = pickle.load(f)
        net = data['ema'].to(device)  # 抓取data字典中的ema模型
        if encoder is None:
            encoder = data.get('encoder', None)  # data字典中拥有ema模型对象的解码器
            if encoder is None:
                encoder = dnnlib.util.construct_class_by_name(class_name='training.encoders.StandardRGBEncoder')
    assert net is not None

    # Load guidance network.
    if isinstance(gnet, str):
        if verbose:
            dist.print0(f'Loading guiding network from {gnet} ...')
        with dnnlib.util.open_url(gnet, verbose=(verbose and dist.get_rank() == 0)) as f:
            gnet = pickle.load(f)['ema'].to(device)
    if gnet is None:
        gnet = net

    # Initialize encoder.
    assert encoder is not None
    if verbose:
        dist.print0(f'Setting up {type(encoder).__name__}...')
    encoder.init(device)  # 在像素空间中无作用
    if encoder_batch_size is not None and hasattr(encoder, 'batch_size'):
        encoder.batch_size = encoder_batch_size

    # Other ranks follow.0号进程下载任务完成等待其他进程到达此处一起完成后续任务
    if dist.get_rank() == 0:
        torch.distributed.barrier()

    # Divide seeds into batches.
    # 将生成样本的总数/GPU总batch=总共需要的batch数量（向上取整）
    num_batches = max((len(seeds) - 1) // (max_batch_size * dist.get_world_size()) + 1, 1) * dist.get_world_size()
    rank_batches = np.array_split(np.arange(len(seeds)), num_batches)[dist.get_rank():: dist.get_world_size()]
    if verbose:
        dist.print0(f'Generating {len(seeds)} images...')

    # Return an iterable over the batches.
    class ImageIterable:
        def __len__(self):
            return len(rank_batches)

        def __iter__(self):
            # Loop over batches.
            for batch_idx, indices in enumerate(rank_batches):
                r = dnnlib.EasyDict(images=None, labels=None, noise=None, batch_idx=batch_idx,
                                    num_batches=len(rank_batches), indices=indices)
                r.seeds = [seeds[idx] for idx in indices]  # 获取当前进程这一个batch的所有随机种子，放在一个列表中
                if len(r.seeds) > 0:

                    # Pick noise and labels.
                    rnd = StackedRandomGenerator(device, r.seeds)
                    r.noise = rnd.randn([len(r.seeds), net.img_channels, net.img_resolution, net.img_resolution],
                                        device=device)  # ODE轨迹的起始点xT  [batch, C, H, W]
                    r.labels = None
                    if net.label_dim > 0:
                        # torch.eye(net.label_dim, device=device)生成一个N*N的单位阵
                        # rnd.randint(net.label_dim, size=[len(r.seeds)], device=device)生成len(r.seeds)个范围在0~net.label_dim的随机数
                        r.labels = torch.eye(net.label_dim, device=device)[
                            rnd.randint(net.label_dim, size=[len(r.seeds)],
                                        device=device)]  # 形状为[batch, net.label_dim]的独热码
                        if class_idx is not None:  # 若用户指定了类别信息就清零独热码，让class_idx那一列元素置1
                            r.labels[:, :] = 0
                            r.labels[:, class_idx] = 1

                    # Generate images.
                    latents = dnnlib.util.call_func_by_name(func_name=sampler_fn, net=net, noise=r.noise,
                                                            labels=r.labels, gnet=gnet, randn_like=rnd.randn_like,
                                                            **sampler_kwargs)
                    r.images = encoder.decode(latents)  # 解码回正常的RGB

                    # Save images.
                    if outdir is not None:
                        for seed, image in zip(r.seeds, r.images.permute(0, 2, 3, 1).cpu().numpy()):
                            image_dir = os.path.join(outdir, f'{seed // 1000 * 1000:06d}') if subdirs else outdir
                            os.makedirs(image_dir, exist_ok=True)
                            PIL.Image.fromarray(image, 'RGB').save(os.path.join(image_dir, f'{seed:06d}.png'))

                # Yield results.
                torch.distributed.barrier()  # keep the ranks in sync
                yield r

    return ImageIterable()


# ----------------------------------------------------------------------------
# Parse a comma separated list of numbers or ranges and return a list of ints.
# Example: '1,2,5-10' returns [1, 2, 5, 6, 7, 8, 9, 10]
# 解析以逗号分隔的数字或范围列表，并返回一个整数列表。用作每个生成样本使用不同的随机种子生成随机噪声
# 示例：'1,2,5-10' 返回 [1, 2, 5, 6, 7, 8, 9, 10]

def parse_int_list(s):
    if isinstance(s, list):
        return s
    ranges = []
    range_re = re.compile(r'^(\d+)-(\d+)$')
    for p in s.split(','):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            ranges.append(int(p))
    return ranges


# ----------------------------------------------------------------------------
# Command line interface.

@click.command()
@click.option('--preset', help='Configuration preset', metavar='STR', type=str, default=None)  # 使用NVIDIA的预训练模型的序列化对象
@click.option('--net', help='Main network pickle filename', metavar='PATH|URL', type=str, default=None)  # 使用本地主模型，提供地址
@click.option('--gnet', help='Guiding network pickle filename', metavar='PATH|URL', type=str,
              default=None)  # 使用本地引导模型，提供地址
@click.option('--outdir', help='Where to save the output images', metavar='DIR', type=str, required=True)  # 采样数据存放地址
@click.option('--subdirs', help='Create subdirectory for every 1000 seeds', is_flag=True)  # 每1K个样本放在一个目录里面
@click.option('--seeds', help='List of random seeds (e.g. 1,2,5-10)', metavar='LIST', type=parse_int_list,
              default='16-19', show_default=True)  # --seeds=0-49999，为每个初始噪声赋予单独的随机种子，确保样本初始位置不同
@click.option('--class', 'class_idx', help='Class label  [default: random]', metavar='INT', type=click.IntRange(min=0),
              default=None)  # 类别标签若显式指定某一类别，那么所有图像均为此类别，否则所有图像类别为随机
@click.option('--batch', 'max_batch_size', help='Maximum batch size', metavar='INT', type=click.IntRange(min=1),
              default=32, show_default=True)  # 每次生成多少个图像
@click.option('--steps', 'num_steps', help='Number of sampling steps', metavar='INT', type=click.IntRange(min=1),
              default=32, show_default=True)
@click.option('--sigma_min', help='Lowest noise level', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True),
              default=0.002, show_default=True)
@click.option('--sigma_max', help='Highest noise level', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True),
              default=80, show_default=True)
@click.option('--rho', help='Time step exponent', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True),
              default=7, show_default=True)
@click.option('--guidance', help='Guidance strength  [default: 1; no guidance]', metavar='FLOAT', type=float,
              default=None)
@click.option('--S_churn', 'S_churn', help='Stochasticity strength', metavar='FLOAT', type=click.FloatRange(min=0),
              default=0, show_default=True)
@click.option('--S_min', 'S_min', help='Stoch. min noise level', metavar='FLOAT', type=click.FloatRange(min=0),
              default=0, show_default=True)
@click.option('--S_max', 'S_max', help='Stoch. max noise level', metavar='FLOAT', type=click.FloatRange(min=0),
              default='inf', show_default=True)
@click.option('--S_noise', 'S_noise', help='Stoch. noise inflation', metavar='FLOAT', type=float, default=1,
              show_default=True)
def cmdline(preset, **opts):
    """Generate random images using the given model.

    Examples:

    \b
    # Generate a couple of images and save them as out/*.png
    python generate_images.py --preset=edm2-img512-s-guid-dino --outdir=out

    \b
    # Generate 50000 images using 8 GPUs and save them as out/*/*.png
    torchrun --standalone --nproc_per_node=8 generate_images.py \\
        --preset=edm2-img64-s-fid --outdir=out --subdirs --seeds=0-49999
    """
    opts = dnnlib.EasyDict(opts)

    # Apply preset.使用预设参数；！！！但手动设置的参数优先级大于预设参数
    if preset is not None:
        if preset not in config_presets:
            raise click.ClickException(f'Invalid configuration preset "{preset}"')
        for key, value in config_presets[preset].items():
            if opts[key] is None:
                opts[key] = value

    # Validate options.
    if opts.net is None:
        raise click.ClickException('Please specify either --preset or --net')
    if opts.guidance is None or opts.guidance == 1:
        opts.guidance = 1
        opts.gnet = None
    elif opts.gnet is None:
        raise click.ClickException('Please specify --gnet when using guidance')

    # Generate.
    dist.init()
    image_iter = generate_images(**opts)  # 1.存储生成样本; 2.返回数据的可迭代对象
    # image_iter为dnnlib.EasyDict (图像、标签、噪声、批次索引、批次数量、索引、种子)的可迭代对象
    for _r in tqdm.tqdm(image_iter, unit='batch', disable=(dist.get_rank() != 0)):
        # TODO: 可进行对结果的后续处理
        pass


# ----------------------------------------------------------------------------

if __name__ == "__main__":
    cmdline()

# ----------------------------------------------------------------------------
