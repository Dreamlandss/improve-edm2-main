# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

# The original code in this file has been modified.
# 新增：1.在原有loss上增加频率加强以及添加噪声与时间依赖 第62行

"""Main training loop."""

import os
import time
import copy
import pickle
import psutil
import numpy as np
import torch
import dnnlib
from torch_utils import distributed as dist
from torch_utils import training_stats
from torch_utils import persistence
from torch_utils import misc
from training.networks_edm2 import MPConv


# ----------------------------------------------------------------------------
# Uncertainty-based loss function (Equations 14,15,16,21) proposed in the
# paper "Analyzing and Improving the Training Dynamics of Diffusion Models".

@persistence.persistent_class
class EDM2Loss:
    def __init__(self, P_mean=-0.4, P_std=1.0, sigma_data=0.5):
        # lnσ ~ N(P_mean, P_std²)
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, images, labels=None, augment_pipe=None):
        """
        EDM2的loss函数，在EDM的基础上引入了多任务学习
        Args:
            net: Dθ(xt, t, c, aug)
            images: xt[batch, c, h, w]
            labels: [class_num]
            augment_pipe: [9]数据增强的信息
        Returns: loss表达式
        """
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)  # [batch, 1, 1, 1] ~ N(0, 1)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()  # N(P_mean, P_std²) sample出lnσ，取对数得到σ
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2  # λ(σ)
        # 将数据进行数据增强：y为原图x0增强后的结果[batch, c, h, w], augment_labels为数据增强的标签[batch, 9]
        images, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        noise = torch.randn_like(images) * sigma  # n
        denoised, logvar = net(images + noise, sigma, labels, return_logvar=True, augment_labels=augment_labels)
        # loss = Eσ[(λ(σ)/lnσ².exp()) * ((denoised - images) ** 2) + lnσ²]
        loss = (weight / logvar.exp()) * ((denoised - images) ** 2) + logvar
        return loss


# Modified
def get_gaussian_kernel(sigma=1.0, device='cuda'):
    kernel_size = int(6 * sigma + 1)

    if kernel_size % 2 == 0:
        kernel_size += 1

    ax = torch.arange(kernel_size, device=device) - kernel_size // 2
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')

    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()

    return kernel


def gaussian_blur(x, kernel):
    B, C, H, W = x.shape

    pad_size = kernel.shape[-1] // 2

    # replicate padding
    x_padded = torch.nn.functional.pad(
        x,
        (pad_size, pad_size, pad_size, pad_size),
        mode='replicate'
    )

    kernel = kernel.expand(C, 1, *kernel.shape)

    return torch.nn.functional.conv2d(
        x_padded,
        kernel,
        padding=0,
        groups=C
    )


# !!!*******************在原有loss上增加频率加强以及添加噪声与时间依赖*******************
@persistence.persistent_class
class EDM2LossNoiseTime(torch.nn.Module):
    def __init__(self, P_mean=-0.4, P_std=1.0, sigma_data=0.5, lambda0=1.0):
        super().__init__()  # ❗必须第一行
        # lnσ ~ N(P_mean, P_std²)
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

        self.lambda0 = lambda0
        self.sigma_1 = get_gaussian_kernel(0.4)
        self.sigma_2 = get_gaussian_kernel(1.2)

        # 记录原始步数用于条件判断，以及对数值用于分母
        self.act_step = 0.0
        self.max_step = 7e7
        self.register_buffer('log_T_max', torch.log(torch.tensor(1.0 + (self.max_step - self.act_step))))

    def dog_hpf(self, x):
        blur1 = gaussian_blur(x, self.sigma_1)
        blur2 = gaussian_blur(x, self.sigma_2)
        return blur1 - blur2

    def apply_phi(self, x, lambda_hpf):
        hpf = self.dog_hpf(x)
        return x + lambda_hpf * hpf

    def __call__(self, net, images, labels=None, augment_pipe=None, t=None):
        """
        EDM2的loss函数，在EDM的基础上引入了多任务学习
        Args:
            net: Dθ(xt, t, c, aug)
            images: xt[batch, c, h, w]
            labels: [class_num]
            augment_pipe: [9]数据增强的信息
        Returns: loss表达式
        """
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)  # [batch, 1, 1, 1] ~ N(0, 1)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()  # N(P_mean, P_std²) sample出lnσ，取对数得到σ
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2  # λ(σ)
        # 将数据进行数据增强：y为原图x0增强后的结果[batch, c, h, w], augment_labels为数据增强的标签[batch, 9]
        images, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        noise = torch.randn_like(images) * sigma  # n

        denoised, logvar = net(images + noise, sigma, labels, return_logvar=True, augment_labels=augment_labels)
        # !!!*******************如需关闭多任务学习请使用下面*******************
        # denoised = net(images + noise, sigma, labels, return_logvar=False, augment_labels=augment_labels)

        # 时间步依赖（关键）
        # 先计算噪声调度
        log_sigma = torch.log(sigma)
        f_noise = torch.exp(
            - ((log_sigma - self.P_mean) ** 2) / (2 * self.P_std ** 2)
        )
        f_time = 0.0
        t_val = float(t)  # 确保取到纯 Python 标量数值
        if self.act_step <= t_val < self.max_step:
            # 用真实偏移步数 (t_val - self.act_step) 转 Tensor
            t_tensor = torch.as_tensor(t_val - self.act_step, dtype=images.dtype, device=images.device)
            f_time = torch.log1p(t_tensor) / self.log_T_max
        elif t_val >= self.max_step:
            f_time = 1.0

        lambda_t = self.lambda0 * f_noise * f_time  # 或者 exp(-sigma)
        phi_pred = self.apply_phi(denoised, lambda_t)
        # phi_gt = self.apply_phi(images, lambda_t).detach()
        with torch.no_grad():
            phi_gt = self.apply_phi(images, lambda_t)

        # loss = Eσ[(λ(σ)/lnσ².exp()) * ((denoised - images) ** 2) + lnσ²]
        # 新增！！！
        loss = (weight / logvar.exp()) * ((phi_pred - phi_gt) ** 2) + logvar
        # !!!*******************如需关闭多任务学习请使用下面*******************
        # loss = weight * ((phi_pred - phi_gt) ** 2)

        return loss
# Modified


# ----------------------------------------------------------------------------
# Learning rate decay schedule used in the paper "Analyzing and Improving
# the Training Dynamics of Diffusion Models".
# 为解决学习衰减慢的问题引入系数主动衰减学习率。
# Modified
def learning_rate_schedule(cur_nimg, batch_size, ref_lr=100e-4, ref_batches=70e3, rampup_Mimg=1.0):
    """
    动态学习率
    Args:
        cur_nimg: 当前已经训练过的图片总数
        batch_size:一个batch多少个样本
        ref_lr: 参考学习率（在特定 batch 数量下对应的学习率）
        ref_batches: 参考 batch 数，当训练batch数量超过此值时学习率开始衰减
                            这个数字和 ref_lr 一起决定了“平方根衰减”的起点
        rampup_Mimg: warm-up 阶段要训练多少百万张图
    Returns: 当前的学习率
    """
    lr = ref_lr  # 起始训练时的学习率0.01
    if ref_batches > 0:
        # 当训练的图像量超过某个阈值后，学习率开始按 1/√(训练图像数) 衰减
        lr /= np.sqrt(max(cur_nimg / (ref_batches * batch_size), 1))
    if rampup_Mimg > 0:
        # warm-up预热阶段，此时loss值很大所以此时的梯度很大若不提供较小的学习率模型参数会出现NAN
        lr *= min(cur_nimg / (rampup_Mimg * 1e6), 1)
    # cifar-10
    if 3.57e7 <= cur_nimg < 3.77e7:
        lr = 0.0075
    if 3.77e7 <= cur_nimg < 4.29e7:
        lr = 0.0050
    if 4.29e7 <= cur_nimg < 5.00e7:
        lr = 0.0030
    if 5.00e7 <= cur_nimg < 5.39e7:
        lr = 0.0020
    if 5.39e7 <= cur_nimg < 6.39e7:
        lr = 0.0018
    if 6.39e7 <= cur_nimg < 7.89e7:
        lr = 0.0016
    if 7.89e7 <= cur_nimg < 8.89e7:
        lr = 0.00155
    if 8.89e7 <= cur_nimg < 10.89e7:
        lr = 0.0014
    # CIFAR-10在配置F上lr请使用此段可以获取较优的FID，但即使不使用仍然可以看到明显的后期fid恶化/波动现象减弱
    # if 5.00e7 <= cur_nimg < 5.39e7:
    #     lr = 0.0027
    # if 5.39e7 <= cur_nimg < 6.39e7:
    #     lr = 0.0023
    # if 6.39e7 <= cur_nimg < 7.89e7:
    #     lr = 0.002
    # if 7.89e7 <= cur_nimg < 8.89e7:
    #     lr = 0.0018
    # if 8.89e7 <= cur_nimg < 10.89e7:
    #     lr = 0.0015
    if 10.89e7 <= cur_nimg < 11.89e7:
        lr = 0.00135
    if 11.89e7 <= cur_nimg < 12.89e7:
        lr = 0.00130
    if 12.89e7 <= cur_nimg < 13.89e7:
        lr = 0.00125
    if 13.89e7 <= cur_nimg < 14.89e7:
        lr = 0.00120
    if 14.89e7 <= cur_nimg < 15.89e7:
        lr = 0.00115
    if 15.89e7 <= cur_nimg < 17.89e7:
        lr = 0.00110
    if 17.89e7 <= cur_nimg:
        lr = 0.00105

    # afhqv2 and ffhq
    # if 3.57e7 <= cur_nimg < 3.77e7:
    #     lr = 0.007
    # if 3.77e7 <= cur_nimg < 4.29e7:
    #     lr = 0.004
    # if 4.29e7 <= cur_nimg < 5.01e7:
    #     lr = 0.0025
    # if 5.01e7 <= cur_nimg < 5.10e7:
    #     lr = 0.0018
    # if 5.10e7 <= cur_nimg < 5.30e7:
    #     lr = 0.0010
    # if 5.30e7 <= cur_nimg < 5.50e7:
    #     lr = 0.0006
    # if 5.50e7 <= cur_nimg < 5.70e7:
    #     lr = 0.0005
    # if 5.70e7 <= cur_nimg < 5.90e7:
    #     lr = 0.0003
    # if 5.90e7 <= cur_nimg < 6.20e7:
    #     lr = 0.00018
    # if 6.20e7 <= cur_nimg < 9.20e7:
    #     lr = 0.00012
    # if 9.20e7 <= cur_nimg < 13.80e7:
    #     lr = 0.00011
    # if 13.20e7 <= cur_nimg < 16.20e7:
    #     lr = 0.00009
    # if 16.20e7 <= cur_nimg:
    #     lr = 0.00008
    return lr
# Modified


# ----------------------------------------------------------------------------
# Main training loop.

def training_loop(
        dataset_kwargs=dict(class_name='training.dataset.ImageFolderDataset', path=None, use_labels=True,
                            xflip=True, cache=True),  # 数据集
        encoder_kwargs=dict(class_name='training.encoders.StabilityVAEEncoder'),
        # 默认使用stable的VAE用作压缩数据，若在像素空间中进行就提供参数training.encoders.StandardRGBEncoder
        data_loader_kwargs=dict(class_name='torch.utils.data.DataLoader', pin_memory=True, num_workers=2,
                                prefetch_factor=2),
        network_kwargs=dict(class_name='training.networks_edm2.Precond', channel_mult=[1, 2, 3, 4],
                            num_blocks=3, attn_resolutions=[8], center_resolutions=[], headwise_attn_output_gate=False,
                            elementwise_attn_output_gate=False),
        loss_kwargs=dict(class_name='training.training_loop.EDM2LossNoise', P_mean=-0.4, P_std=1.0),
        optimizer_kwargs=dict(class_name='torch.optim.Adam', betas=(0.9, 0.99)),
        augment_kwargs=None,  # 默认不启用数据增强
        lr_center_mult=1.0,  # 中心权重的学习率倍数
        lr_kwargs=dict(func_name='training.training_loop.learning_rate_schedule', ref_lr=100e-4, ref_batches=70e3),
        ema_kwargs=dict(class_name='training.phema.PowerFunctionEMA'),
        # training.phema.PowerFunctionEMA需要使用传统EMA就调整为: training.phema.TraditionalEMA

        run_dir='.',  # Output directory.输出目录
        seed=0,  # Global random seed.
        batch_size=512,  # Total batch size for one training iteration.每次参数更新使用的batch数量=n*GPU_num*batch_gpu
        batch_gpu=None,  # Limit batch size per GPU. None = no limit.单个GPU由于显存有限设定其单张batch限制
        total_nimg=8 << 30,  # Train for a total of N training images. 8 * 2的30次方，参与训练的总样本数量
        slice_nimg=None,
        # ！！！Train for a maximum of N training images in one invocation. None = no limit.在原有基础上添加训练样本数量用作训练有条件模型
        status_nimg=128 << 10,  # Report status every N training images. None = disable.训练多少样本报告一次当前训练状态（如损失值、进度等）
        snapshot_nimg=1 << 20,  # Save network snapshot every N training images. None = disable.快照保存频率，保存一次模型权重（网络快照）
        checkpoint_nimg=5 << 20,  # 检查点保存频率
        # Save state checkpoint every N training images. None = disable.保存一次训练状态检查点。这包括模型权重、优化器状态、学习率等，用于在训练中断后可以完全恢复。

        loss_scaling=1,  # Loss scaling factor for reducing FP16 under/overflows.在进行反向传播前乘的系数防止数值下溢（与混合精度训练类似）
        # 在反向传播完之后、optimizer.step() 之前，强制把所有 NaN/Inf 梯度替换成 0，
        # 防止一卡出现异常导致所有卡全部爆炸
        force_finite=True,  # Get rid of NaN/Inf gradients before feeding them to the optimizer.一定要开启
        # 让 cuDNN 在后台自动测试所有可能的卷积算法，第一次遇到某个 input shape 时会慢几秒，但之后同 shape 下能提速 20–50%
        # Karras 团队训练全是固定分辨率（64x64、256x256 等），所以 benchmark 收益极大
        cudnn_benchmark=True,  # Enable torch.backends.cudnn.benchmark?
        device=torch.device('cuda'),
):
    # *********************************CPU随机种子设定与GPU计算精度初始化****************************************
    # Initialize.
    prev_status_time = time.time()
    misc.set_random_seed(seed, dist.get_rank())  # 设置pytorch与np在cpu上的随机种子，保证分布式可复现
    # 若设定为True，则在程序启动时，cuDNN 会针对当前的 GPU 和输入张量尺寸，运行多种不同的卷积算法
    # 它会计时这些算法的执行速度，并选择其中最快的算法，将其缓存起来
    # 在接下来的整个训练或推理过程中，只要遇到具有相同尺寸的输入张量和卷积层，cuDNN 就会直接使用这个预先选好的最快算法，从而显著提高运行速度
    # 代价： 在第一次运行具有新尺寸的卷积操作时，会有额外的预热时间（即搜索最佳算法的时间）
    # 若设定为False，则cuDNN 会使用其启发式算法来选择一个它认为合理的算法，而不会进行运行时基准测试和调优
    # 选取的算法可能不是最快的，导致整体训练或推理速度可能不如开启 benchmark
    torch.backends.cudnn.benchmark = cudnn_benchmark  # 提升运算速度
    # 彻底关闭 NVIDIA 在 Ampere（A100/H100）架构上默认开启的 TensorFloat-32（TF32）加速
    # TF32 是 NVIDIA 为了加速大模型训练搞的“假 FP32”：用 FP32 的接口，但内部用 FP19 精度算
    # 如果开启这个，速度能快 3–10 倍，但精度显著下降，尤其对扩散模型这种对数值极其敏感的任务是毒药
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # 如果开启会导致矩阵乘法全程使用半精度计算，而关闭就会使得矩阵计算时使用单精度
    # 对其结果的存储使用半精度，提高运算精度虽然会减慢运算速度。
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    # *********************************CPU随机种子设定与GPU计算精度初始化****************************************

    # *********************************计算每块GPU的batch数量与单次传播的batch数量****************************************
    # Validate batch size.
    # 我想用 2048 这么大的总 batch（经验证对扩散模型收敛最好），
    # 但我显存只有 80GB（A100/H100），单卡最多放 batch_gpu = 64，怎么办？
    batch_gpu_total = batch_size // dist.get_world_size()  # 获取每个GPU的batch数量
    if batch_gpu is None or batch_gpu > batch_gpu_total:  # 若每个GPU没有batch限制或者限制大于现有的batch
        batch_gpu = batch_gpu_total  # 每个GPU的batch数量，因为每个GPU现存有限所以一般无法执行这个
    num_accumulation_rounds = batch_gpu_total // batch_gpu  # 计算每个GPU累计多少次再进行梯度更新
    # *********************************计算每块GPU的batch数量与单次传播的batch数量****************************************

    # *********************************输入参数检查****************************************
    assert batch_size == batch_gpu * num_accumulation_rounds * dist.get_world_size()  # 保证每个GPU一次的batch数量*累计次数*GPU数量=总batch数
    assert total_nimg % batch_size == 0  # 保证总的样本数量=n*总batch
    assert slice_nimg is None or slice_nimg % batch_size == 0  # 额外添加的样本数量与batch对齐
    assert status_nimg is None or status_nimg % batch_size == 0  # 权重保存频率与batch对齐
    assert snapshot_nimg is None or (
            snapshot_nimg % batch_size == 0 and snapshot_nimg % 1024 == 0)  # 快照保存频率与batch和1024对齐
    assert checkpoint_nimg is None or (
            checkpoint_nimg % batch_size == 0 and checkpoint_nimg % 1024 == 0)  # 检查点保存频率与batch和1024对齐
    # *********************************输入参数检查****************************************

    # *********************************初始化网络****************************************
    # Setup dataset, encoder, and network.
    # 根据当前数据集图像信息与所使用的VAE信息初始化net对象
    dist.print0('Loading dataset...')
    dataset_kwargs['xflip'] = True if augment_kwargs is None else False  # 如果没有数据增强开启水平翻转否则关闭
    dataset_obj = dnnlib.util.construct_class_by_name(**dataset_kwargs)  # 获取处理完成的数据集对象
    ref_image, ref_label = dataset_obj[0]  # 获取其中一张图像进行信息获取[C, H, W]
    dist.print0('Setting up encoder...')
    encoder = dnnlib.util.construct_class_by_name(**encoder_kwargs)  # 获取stable VAE对象
    ref_image = encoder.encode_latents(
        torch.as_tensor(ref_image).to(device).unsqueeze(0))  # 将图像压缩至潜空间并添加一个维度[1, c, h, w]
    dist.print0('Constructing network...')
    interface_kwargs = dict(img_resolution=ref_image.shape[-1], img_channels=ref_image.shape[1],
                            label_dim=ref_label.shape[-1])  # 将图像的分辨率信息，通道信息和有多少类别信息封装在字典里
    net = dnnlib.util.construct_class_by_name(**network_kwargs, **interface_kwargs)  # 获取神经网络，输出去噪器D和不确定性logvar
    net.train().requires_grad_(True).to(device)  # 将ADM神经网络所有参数设定为可学习，并开启训练模式
    # *********************************初始化网络****************************************

    # *********************************测试网络中是否存在问题以及报告网络信息****************************************
    # Print network summary.0号GUP输出网络前向传播测试结果
    # 给网络赋予一个输入进行前向传播，输入图像[batch, C, H, W]，噪声[batch], 类别标签[batch, label_dim]
    if dist.get_rank() == 0:
        misc.print_module_summary(net, [
            torch.zeros([batch_gpu, net.img_channels, net.img_resolution, net.img_resolution], device=device),
            torch.ones([batch_gpu], device=device),
            torch.zeros([batch_gpu, net.label_dim], device=device),
        ], max_nesting=2)  # 展开到第 2 层，防止打印几万行
    # *********************************测试网络中是否存在问题以及报告网络信息****************************************

    # *********************************初始化当前状态，ddp，loss，opt，ema****************************************
    # Setup training state.
    dist.print0('Setting up training state...')
    state = dnnlib.EasyDict(cur_nimg=0, total_elapsed_time=0)  # 当前状态：1.样本指针 2.消耗时间
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device], find_unused_parameters=True)
    loss_fn = dnnlib.util.construct_class_by_name(**loss_kwargs)  # 创建损失函数
    augment_pipe = dnnlib.util.construct_class_by_name(
        **augment_kwargs) if augment_kwargs is not None else None  # 创建数据增强管道
    # Modified
    # -------------------------------引入修改对采用权重中心化的权重赋予更大的学习率  ！！！本工作不使用此项改动----------------------------------
    center_params = []  # 用于存放中心化的参数
    other_params = []  # 用于存放不需要中心化的参数
    # 变量所有参数将所有MPConv类型权重中center属性为True的参数加入center_params，其他参数加入other_params分为两组
    for module in net.modules():
        is_center_mpconv = isinstance(module, MPConv) and getattr(module, "center", False)

        for p in module.parameters(recurse=False):
            if not p.requires_grad:
                continue
            if is_center_mpconv:
                center_params.append(p)
            else:
                other_params.append(p)
    # 将优化器中参数分为两组：中心化的和非中心化的。中心化的那组参数学习率设为默认学习率的1.2倍，其他参数学习率设为默认学习率
    optimizer = dnnlib.util.construct_class_by_name(
        **optimizer_kwargs,
        params=[
            {
                "params": center_params,
                "lr_mult": lr_center_mult,
            },
            {
                "params": other_params,
                "lr_mult": 1.0,
            },
        ],
    )
    # 打印优化器参数组信息
    dist.print0('==== Optimizer param groups (init) ====')
    for i, g in enumerate(optimizer.param_groups):
        dist.print0(
            f'Group {i}: '
            f'lr_mult={g.get("lr_mult", 1.0)}, '
            f'n_params={sum(p.numel() for p in g["params"])}'
        )

    # -------------------------------引入修改对采用权重中心化的权重赋予更大的学习率  ！！！本工作不使用此项改动----------------------------------
    # Modified
    # optimizer = dnnlib.util.construct_class_by_name(params=net.parameters(), **optimizer_kwargs)  # 创建优化器
    ema = dnnlib.util.construct_class_by_name(net=net, **ema_kwargs) if ema_kwargs is not None else None  # EMA
    # *********************************初始化当前状态，ddp，loss，opt，ema****************************************

    # *********************************加载checkpoint****************************************
    # Load previous checkpoint and decide how long to train.加载检查点并决定训练时间
    checkpoint = dist.CheckpointIO(state=state, net=net, loss_fn=loss_fn, optimizer=optimizer, ema=ema)  # 初始化checkpoint
    checkpoint.load_latest(run_dir)  # 加载最新保存的检查点参数
    stop_at_nimg = total_nimg  # 设定样本指针停止位置
    if slice_nimg is not None:
        # 比原总训练图像多训练的图像数量若不为空则移动停止指针位置，但确保此位置与检查点保存频率相同否则相当于没有训练
        granularity = checkpoint_nimg if checkpoint_nimg is not None else snapshot_nimg if snapshot_nimg is not None else batch_size
        slice_end_nimg = (
                                 state.cur_nimg + slice_nimg) // granularity * granularity  # round down 向下取整保证多出来的图像数量可以被检查点保存到
        stop_at_nimg = min(stop_at_nimg, slice_end_nimg)
    assert stop_at_nimg > state.cur_nimg  # 确保当前指针位置没有溢出
    # 显示出样本指针当前位置目标位置
    dist.print0(f'Training from {state.cur_nimg // 1000} kimg to {stop_at_nimg // 1000} kimg:')
    dist.print0()
    # *********************************加载checkpoint****************************************

    # Main training loop.
    # 获取一个无限采样器，每个GPU被平均分配到一份独一无二的一份数据集，而且每个epoch都能拿到的不一样
    # 而且从state.cur_nimg样本开始保证中途杀死进程后复原之后不会出现问题
    dataset_sampler = misc.InfiniteSampler(dataset=dataset_obj, rank=dist.get_rank(),
                                           num_replicas=dist.get_world_size(), seed=seed, start_idx=state.cur_nimg)
    # 获得一个迭代器，每次取出batch_gpu批数据
    dataset_iterator = iter(
        dnnlib.util.construct_class_by_name(dataset=dataset_obj, sampler=dataset_sampler, batch_size=batch_gpu,
                                            **data_loader_kwargs))
    prev_status_nimg = state.cur_nimg  # 上次打印 status 的位置
    cumulative_training_time = 0  # 本轮启动后累计训练时间（用于计算报告状态所用时间）
    start_nimg = state.cur_nimg  # 本轮启动时的起点（用于切片训练统计）
    stats_jsonl = None  # 后面会打开一个 .jsonl 文件逐行写指标
    # 进入训练（此训练不使用epoch而是使用样本数量为目标）
    while True:
        done = (state.cur_nimg >= stop_at_nimg)  # 当训练过的样本数量超过终止样本数量时循环停止

        # *********************************状态报告****************************************
        # Report status.每隔status_nimg样本报告一次状态，条件二是训练完成或者到达报告次数为True
        # 条件三是起始为0或者当为起始状态为True就是在训练开始时报告一次状态
        if status_nimg is not None and (done or state.cur_nimg % status_nimg == 0) and (
                state.cur_nimg != start_nimg or start_nimg == 0):
            cur_time = time.time()  # 获取当前时间
            state.total_elapsed_time += cur_time - prev_status_time  # 从训练开始到现在累计的时间
            cur_process = psutil.Process(os.getpid())
            cpu_memory_usage = sum(p.memory_info().rss for p in [cur_process] + cur_process.children(recursive=True))
            dist.print0(' '.join(['Status:',
                                  'kimg',  # 当前进度
                                  f"{training_stats.report0('Progress/kimg', state.cur_nimg / 1e3): <9.1f}",
                                  'time',  # 当前训练经历的时间
                                  f"{dnnlib.util.format_time(training_stats.report0('Timing/total_sec', state.total_elapsed_time)): <12s}",
                                  'sec/tick',  # 与上次报告的时间差
                                  f"{training_stats.report0('Timing/sec_per_tick', cur_time - prev_status_time): <8.2f}",
                                  'sec/kimg',  # 每1K张图像耗时
                                  f"{training_stats.report0('Timing/sec_per_kimg', cumulative_training_time / max(state.cur_nimg - prev_status_nimg, 1) * 1e3): <7.3f}",
                                  'maintenance',  # 非训练时间（日志、保存、GC 等）
                                  f"{training_stats.report0('Timing/maintenance_sec', cur_time - prev_status_time - cumulative_training_time): <7.2f}",
                                  'cpumem',  # 当前进程 + 子进程总占 CPU 内存（GB）
                                  f"{training_stats.report0('Resources/cpu_mem_gb', cpu_memory_usage / 2 ** 30): <6.2f}",
                                  'gpumem',  # 当前最高显存占用
                                  f"{training_stats.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(device) / 2 ** 30): <6.2f}",
                                  'reserved',  # CUDA 预留的显存
                                  f"{training_stats.report0('Resources/peak_gpu_mem_reserved_gb', torch.cuda.max_memory_reserved(device) / 2 ** 30):<6.2f}",
                                  ]))
            cumulative_training_time = 0
            prev_status_nimg = state.cur_nimg  # 更新当前进度
            prev_status_time = cur_time  # 更新当前时间
            torch.cuda.reset_peak_memory_stats()  # 清零GPU峰值内存分配统计数据

            # Flush training stats.
            # 调用全局训练统计收集器收集当前进程（GPU）在这一步中产生的所有指标（如损失值 Loss、学习率 LR、内存使用等）。
            # 同步这些指标（通常是取所有进程的平均值或总和）。然后0号GPU完成记录这些指标的任务
            training_stats.default_collector.update()
            if dist.get_rank() == 0:
                if stats_jsonl is None:
                    stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'at')
                fmt = {'Progress/tick': '%.0f', 'Progress/kimg': '%.3f', 'timestamp': '%.3f'}
                items = [(name, value.mean) for name, value in training_stats.default_collector.as_dict().items()] + [
                    ('timestamp', time.time())]
                items = [f'"{name}": ' + (fmt.get(name, '%g') % value if np.isfinite(value) else 'NaN') for name, value
                         in items]
                stats_jsonl.write('{' + ', '.join(items) + '}\n')
                stats_jsonl.flush()

            # Update progress and check for abort.
            dist.update_progress(state.cur_nimg // 1000, stop_at_nimg // 1000)
            if state.cur_nimg == stop_at_nimg and state.cur_nimg < total_nimg:
                # 到达训练终点发出请求暂停的要求
                dist.request_suspend()
            if dist.should_stop() or dist.should_suspend():
                # 分布式管理器同意暂停进行模型参数保存，后循环结束
                done = True
        # *********************************状态报告****************************************

        # *********************************保存网络快照****************************************
        # Save network snapshot.每间隔snapshot_nimg个样本保存一次网络快照（用于事后EMA重建）
        if snapshot_nimg is not None and state.cur_nimg % snapshot_nimg == 0 and (
                state.cur_nimg != start_nimg or start_nimg == 0) and dist.get_rank() == 0:
            # 如果ema类存在就直接调用get方法获取权重，否则检查 optimizer 是否具有 get_ema 方法（某些框架将 EMA
            # 逻辑集成在优化器中），如果是，则调用它。如果上述都没有，则直接使用当前的训练网络 net 作为要保存的对象
            ema_list = ema.get() if ema is not None else optimizer.get_ema(net) if hasattr(optimizer,
                                                                                           'get_ema') else net
            ema_list = ema_list if isinstance(ema_list, list) else [(ema_list, '')]
            for ema_net, ema_suffix in ema_list:
                data = dnnlib.EasyDict(encoder=encoder, dataset_kwargs=dataset_kwargs, loss_fn=loss_fn)
                data.ema = copy.deepcopy(ema_net).cpu().eval().requires_grad_(False).to(torch.float16)
                fname = f'network-snapshot-{state.cur_nimg // 1000:07d}{ema_suffix}.pkl'
                dist.print0(f'Saving {fname} ... ', end='', flush=True)
                with open(os.path.join(run_dir, fname), 'wb') as f:
                    pickle.dump(data, f)
                dist.print0('done')
                del data  # conserve memory
        # *********************************保存网络快照****************************************

        # *********************************保存检查点****************************************
        # Save state checkpoint.
        if checkpoint_nimg is not None and (
                done or state.cur_nimg % checkpoint_nimg == 0) and state.cur_nimg != start_nimg:
            checkpoint.save(os.path.join(run_dir, f'training-state-{state.cur_nimg // 1000:07d}.pt'))
            # 检查模型的参数和缓冲区在保存这一关键时刻是完全相同的。如果不同，抛出异常，防止将一个不稳定的或有问题的状态保存为检查点。
            misc.check_ddp_consistency(net)
        # *********************************保存检查点****************************************

        # Done?
        if done:
            break

        # Evaluate loss and accumulate gradients.计算损失和梯度累加
        batch_start_time = time.time()
        misc.set_random_seed(seed, dist.get_rank(), state.cur_nimg)
        optimizer.zero_grad(set_to_none=True)  # set_to_none=True直接将旧的梯度张量清除而不是置零
        for round_idx in range(num_accumulation_rounds):  # 因为每块GPU不能承受大batch的训练所以将其分为n份，计算完成后再进行参数更新
            # 设置第二个参数的作用是保证：只有在最后一个累积循环中，ddp_sync 才会允许梯度同步发生节省算力
            with misc.ddp_sync(ddp, (round_idx == num_accumulation_rounds - 1)):
                images, labels = next(dataset_iterator)
                images = encoder.encode_latents(images.to(device))
                loss = loss_fn(net=ddp, images=images, labels=labels.to(device), augment_pipe=augment_pipe,
                               t=state.cur_nimg)
                training_stats.report('Loss/loss', loss)
                loss.sum().mul(loss_scaling / batch_gpu_total).backward()  # 带有缩放损失的MSE

        # Run optimizer and update weights.参数更新（学习率自定义为带有预热和衰减的）
        # 自定义的带预热和衰减的因子的学习率
        lr = dnnlib.util.call_func_by_name(cur_nimg=state.cur_nimg, batch_size=batch_size, **lr_kwargs)
        training_stats.report('Loss/learning_rate', lr)
        for g in optimizer.param_groups:
            # ----------------------将使用权重中心化的参数学习率放大以抵消中心化带来的有效学习率衰减  ！！！本工作不使用此项改进---------------------
            lr_mult = g.get('lr_mult', 1.0)
            g['lr'] = lr * lr_mult
            # ------------------------------------------------------------------------------------------------------
        if state.cur_nimg == 0:
            dist.print0('==== Learning rate check (step 0) ====')
            for i, g in enumerate(optimizer.param_groups):
                dist.print0(
                    f'Group {i}: '
                    f'base_lr={lr:.4e}, '
                    f'lr_mult={g.get("lr_mult", 1.0)}, '
                    f'actual_lr={g["lr"]:.4e}'
                )

        if force_finite:
            # 若开启异常值检测，将梯度张量中所有的异常值NaN和正负无穷大替换为0，防止其影响后续训练
            for param in net.parameters():
                if param.grad is not None:
                    torch.nan_to_num(param.grad, nan=0, posinf=0, neginf=0, out=param.grad)
        optimizer.step()

        # Update EMA and training state.更新EMA模型，更新训练状态（样本指针，训练时间）
        state.cur_nimg += batch_size  # 更新当前样本指针
        if ema is not None:
            ema.update(cur_nimg=state.cur_nimg, batch_size=batch_size)
        cumulative_training_time += time.time() - batch_start_time

# ----------------------------------------------------------------------------
