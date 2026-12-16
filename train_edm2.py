# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

# The original code in this file has been modified.
# 新增：1.cifar-10, afhqv2-64和ffhq-64训练配置 第55行; 2.非泄露数据增强 第130,233行

"""Train diffusion models according to the EDM2 recipe from the paper
"Analyzing and Improving the Training Dynamics of Diffusion Models"."""

import os
import json
import warnings
import click
import torch
import dnnlib
from torch_utils import distributed as dist
import training.training_loop

warnings.filterwarnings('ignore', 'You are using `torch.load` with `weights_only=False`')

# ----------------------------------------------------------------------------
# Configuration presets.
# duration -> total_nimg; batch -> batch_size; channels -> u-net的基本通道数; lr -> 最大学习率
# decay -> 训练多少batch之后学习率开始衰减; dropout -> u-net网络的随机丢弃率;

config_presets = {
    'edm2-img512-xxs': dnnlib.EasyDict(duration=2048 << 20, batch=2048, channels=64, lr=0.0170, decay=70000,
                                       dropout=0.00, P_mean=-0.4, P_std=1.0),
    'edm2-img512-xs': dnnlib.EasyDict(duration=2048 << 20, batch=2048, channels=128, lr=0.0120, decay=70000,
                                      dropout=0.00, P_mean=-0.4, P_std=1.0),
    'edm2-img512-s': dnnlib.EasyDict(duration=2048 << 20, batch=2048, channels=192, lr=0.0100, decay=70000,
                                     dropout=0.00, P_mean=-0.4, P_std=1.0),
    'edm2-img512-m': dnnlib.EasyDict(duration=2048 << 20, batch=2048, channels=256, lr=0.0090, decay=70000,
                                     dropout=0.10, P_mean=-0.4, P_std=1.0),
    'edm2-img512-l': dnnlib.EasyDict(duration=1792 << 20, batch=2048, channels=320, lr=0.0080, decay=70000,
                                     dropout=0.10, P_mean=-0.4, P_std=1.0),
    'edm2-img512-xl': dnnlib.EasyDict(duration=1280 << 20, batch=2048, channels=384, lr=0.0070, decay=70000,
                                      dropout=0.10, P_mean=-0.4, P_std=1.0),
    'edm2-img512-xxl': dnnlib.EasyDict(duration=896 << 20, batch=2048, channels=448, lr=0.0065, decay=70000,
                                       dropout=0.10, P_mean=-0.4, P_std=1.0),
    'edm2-img64-xs': dnnlib.EasyDict(duration=1024 << 20, batch=2048, channels=128, lr=0.0120, decay=35000,
                                     dropout=0.00, P_mean=-0.8, P_std=1.6),
    'edm2-img64-s': dnnlib.EasyDict(duration=1024 << 20, batch=2048, channels=192, lr=0.0100, decay=35000, dropout=0.00,
                                    P_mean=-0.8, P_std=1.6),
    'edm2-img64-m': dnnlib.EasyDict(duration=2048 << 20, batch=2048, channels=256, lr=0.0090, decay=35000, dropout=0.10,
                                    P_mean=-0.8, P_std=1.6),
    'edm2-img64-l': dnnlib.EasyDict(duration=1024 << 20, batch=2048, channels=320, lr=0.0080, decay=35000, dropout=0.10,
                                    P_mean=-0.8, P_std=1.6),
    'edm2-img64-xl': dnnlib.EasyDict(duration=640 << 20, batch=2048, channels=384, lr=0.0070, decay=35000, dropout=0.10,
                                     P_mean=-0.8, P_std=1.6),
    # Modified
    'edm2-cifar10': dnnlib.EasyDict(duration=100 << 20, batch=512, channels=128, lr=0.0170, decay=20000,
                                    dropout=0.13,
                                    P_mean=-1.2, P_std=1.2, channel_mult=[2, 2, 2], num_blocks=4,
                                    attn_resolutions=[16], center_resolutions=[32, 16, 8],
                                    headwise_attn_output_gate=False,
                                    elementwise_attn_output_gate=False, lr_center_mult=1.0),
    'edm2-ffhq64': dnnlib.EasyDict(duration=100 << 20, batch=256, channels=128, lr=0.0170, decay=20000,
                                   dropout=0.05,
                                   P_mean=-1.2, P_std=1.2, channel_mult=[1, 2, 2, 2], num_blocks=4,
                                   attn_resolutions=[16], center_resolutions=[64, 32, 16, 8],
                                   headwise_attn_output_gate=False,
                                   elementwise_attn_output_gate=False, lr_center_mult=1.0),
    'edm2-afhqv2': dnnlib.EasyDict(duration=200 << 20, batch=256, channels=128, lr=0.0170, decay=20000,
                                   dropout=0.25,
                                   P_mean=-1.2, P_std=1.2, channel_mult=[1, 2, 2, 2], num_blocks=4,
                                   attn_resolutions=[16], center_resolutions=[64, 32, 16, 8],
                                   headwise_attn_output_gate=False,
                                   elementwise_attn_output_gate=False, lr_center_mult=1.0),
    # Modified
}


# ----------------------------------------------------------------------------
# Setup arguments for training.training_loop.training_loop().
# 为训练模块中的 training_loop.training_loop() 函数设置参数

def setup_training_config(preset='edm2-img512-s', **opts):
    """
    将preset中的架构参数解析出来，和opt中所有参数合并封装在一个字典中
    Args:
        preset: 预设参数
        **opts: 输出参数
    Returns: 封装了所有参数的字典c
    """
    opts = dnnlib.EasyDict(opts)  # 输入参数
    c = dnnlib.EasyDict()  # 封装进自定义的dict中

    # Preset.模型名称必须在预设值内选择，同时将预设参数替换掉输入参数中为空的部分
    # TODO: ！！！也就是说输入参数优先级高于预设参数
    if preset not in config_presets:
        raise click.ClickException(f'Invalid configuration preset "{preset}"')
    for key, value in config_presets[preset].items():
        if opts.get(key, None) is None:
            opts[key] = value  # 根据预设值给优化器参数字典赋值

    # TODO: Dataset.用于封装数据的torch.utils.data.Dataset类参数（默认使用有条件）（可以使用其他实现类）
    c.dataset_kwargs = dnnlib.EasyDict(class_name='training.dataset.ImageFolderDataset', path=opts.data,
                                       use_labels=opts.get('cond', True))  # 1.实现类 2.数据集文件所在路径 3.是否使用标签 4.其他参数保持默认
    try:
        dataset_obj = dnnlib.util.construct_class_by_name(**c.dataset_kwargs)  # 实例化一下数据封装类
        dataset_channels = dataset_obj.num_channels
        if c.dataset_kwargs.use_labels and not dataset_obj.has_labels:  # 确保输入参数的标签标志位和封装的数据标签输出保持一致
            raise click.ClickException('--cond=True, but no labels found in the dataset')
        del dataset_obj  # conserve memory
    except IOError as err:
        raise click.ClickException(f'--data: {err}')

    # Encoder.若通道数为3则说明在像素空间中训练，通道数为8说明在潜空间中训练
    #
    if dataset_channels == 3:
        c.encoder_kwargs = dnnlib.EasyDict(class_name='training.encoders.StandardRGBEncoder')
    elif dataset_channels == 8:
        c.encoder_kwargs = dnnlib.EasyDict(class_name='training.encoders.StabilityVAEEncoder')
    else:
        raise click.ClickException(f'--data: Unsupported channel count {dataset_channels}')

    # Hyperparameters. 将输出参数opt的dict容器参数取出，同一封装在c中
    c.update(total_nimg=opts.duration, batch_size=opts.batch)
    c.network_kwargs = dnnlib.EasyDict(class_name='training.networks_edm2.Precond', model_channels=opts.channels,
                                       dropout=opts.dropout, channel_mult=opts.channel_mult, num_blocks=opts.num_blocks,
                                       attn_resolutions=opts.attn_resolutions,
                                       center_resolutions=opts.center_resolutions,
                                       headwise_attn_output_gate=opts.headwise_attn_output_gate,
                                       elementwise_attn_output_gate=opts.elementwise_attn_output_gate)  # 网络架构参数 1.u-net架构; 2.u-net基础通道数; 3.随机丢弃率; 输入样本通道数，分辨率，类别数将由数据集样本信息推测不需要手动设定，其余参数均为默认
    # Modified
    # 对小数据集开启数据增强
    if opts.augment:
        c.augment_kwargs = dnnlib.EasyDict(class_name='training.augment.AugmentPipe', p=opts.augment)
        c.augment_kwargs.update(xflip=1e8, yflip=1, scale=1, rotate_frac=1, aniso=1, translate_frac=1)
        c.network_kwargs.augment_dim = 9  # 需要给神经网络额外添加一个9维向量表示数据增强的信息
    # Modified

    c.loss_kwargs = dnnlib.EasyDict(class_name='training.training_loop.EDM2LossNoiseTime', P_mean=opts.P_mean,
                                    P_std=opts.P_std)  # 损失函数参数
    c.lr_kwargs = dnnlib.EasyDict(func_name='training.training_loop.learning_rate_schedule', ref_lr=opts.lr,
                                  ref_batches=opts.decay)  # 动态学习率参数 1.衰减公式类; 2.最大学习率; 3.训练多少batch之后学习率开始衰减
    # Modified，但是不使用设定为1.0
    c.lr_center_mult = opts.get('lr_center_mult', 1.0)  # 中心权重的学习率倍数
    # Modified

    # Performance-related options.
    c.batch_gpu = opts.get('batch_gpu', 0) or None  # 每个GPU分配的batch
    c.network_kwargs.use_fp16 = opts.get('fp16', True)  # 是否开启混合精度运算
    c.loss_scaling = opts.get('ls', 1)  # 混合精度是缩放因子，但是由于此处不需要最好设定为1
    c.cudnn_benchmark = opts.get('bench', True)  # 对卷积开启加速运算

    # I/O-related options.
    c.status_nimg = opts.get('status', 0) or None  # 训练状态报告频率
    c.snapshot_nimg = opts.get('snapshot', 0) or None  # 快照保存频率
    c.checkpoint_nimg = opts.get('checkpoint', 0) or None  # 检查点保存频率
    c.seed = opts.get('seed', 0)  # 随机种子所有GPU共用一个
    return c


# ----------------------------------------------------------------------------
# Print training configuration.

def print_training_config(run_dir, c):
    dist.print0()
    dist.print0('Training config:')
    dist.print0(json.dumps(c, indent=2))
    dist.print0()
    dist.print0(f'Output directory:        {run_dir}')
    dist.print0(f'Dataset path:            {c.dataset_kwargs.path}')
    dist.print0(f'Class-conditional:       {c.dataset_kwargs.use_labels}')
    dist.print0(f'Number of GPUs:          {dist.get_world_size()}')
    dist.print0(f'Batch size:              {c.batch_size}')
    dist.print0(f'Mixed-precision:         {c.network_kwargs.use_fp16}')
    dist.print0()


# ----------------------------------------------------------------------------
# Launch training.

def launch_training(run_dir, c):
    # 只有在0号进程上创建输出目录
    if dist.get_rank() == 0 and not os.path.isdir(run_dir):
        dist.print0('Creating output directory...')
        os.makedirs(run_dir)
        # 将本次训练的所有参数c写入目录中的json文件中
        with open(os.path.join(run_dir, 'training_options.json'), 'wt') as f:
            json.dump(c, f, indent=2)  # indent=2：设置 JSON 文件的缩进为 2 个空格，使其具有良好的可读性

    torch.distributed.barrier()  # 同步进程
    # 将控制台所有输出都写入run_dir/log.txt文件中
    dnnlib.util.Logger(file_name=os.path.join(run_dir, 'log.txt'), file_mode='a', should_flush=True)
    training.training_loop.training_loop(run_dir=run_dir, **c)  # 训练开始


# ----------------------------------------------------------------------------
# Parse an integer with optional power-of-two suffix:
# 'Ki' = kibi = 2^10
# 'Mi' = mebi = 2^20
# 'Gi' = gibi = 2^30

def parse_nimg(s):
    if isinstance(s, int):
        return s
    if s.endswith('Ki'):
        return int(s[:-2]) << 10
    if s.endswith('Mi'):
        return int(s[:-2]) << 20
    if s.endswith('Gi'):
        return int(s[:-2]) << 30
    return int(s)


# ----------------------------------------------------------------------------
# Command line interface.

@click.command()
# Main options.
# 运行的输出目录 training-runs/
@click.option('--outdir', help='Where to save the results', metavar='DIR', type=str, required=True)
# 数据集所在位置 datasets/img512-sd.zip
@click.option('--data', help='Path to the dataset', metavar='ZIP|DIR', type=str, required=True)
@click.option('--cond', help='Train class-conditional model', metavar='BOOL', type=bool, default=True,
              show_default=True)
# 模型架构参数 preset=edm2-img512-xs
@click.option('--preset', help='Configuration preset', metavar='STR', type=str, default='edm2-img512-s',
              show_default=True)
# Hyperparameters.
@click.option('--duration', help='Training duration', metavar='NIMG', type=parse_nimg, default=None)  # 训练使用的样本数量
@click.option('--batch', help='Total batch size', metavar='NIMG', type=parse_nimg, default=None)  # 所有GPU一个batch使用样本数量
@click.option('--channels', help='Channel multiplier', metavar='INT', type=click.IntRange(min=64), default=None)  # 通道数
@click.option('--dropout', help='Dropout probability', metavar='FLOAT', type=click.FloatRange(min=0, max=1),
              default=None)  # 随机丢弃率
@click.option('--augment', help='Augment probability', metavar='FLOAT', type=click.FloatRange(min=0, max=1),
              default=0.00, show_default=True)  # 对于小数据集的特定优化，水平翻转一定开启，Aprob为其他操作开启的概率
@click.option('--P_mean', 'P_mean', help='Noise level mean', metavar='FLOAT', type=float, default=None)
@click.option('--P_std', 'P_std', help='Noise level standard deviation', metavar='FLOAT',
              type=click.FloatRange(min=0, min_open=True), default=None)
@click.option('--lr', help='Learning rate max. (alpha_ref)', metavar='FLOAT',
              type=click.FloatRange(min=0, min_open=True), default=None)  # 最大学习率
@click.option('--decay', help='Learning rate decay (t_ref)', metavar='BATCHES', type=click.FloatRange(min=0),
              default=None)
# Performance-related options.
@click.option('--batch-gpu', help='Limit batch size per GPU', metavar='NIMG', type=parse_nimg, default=0,
              show_default=True)  # 一个GPU运行多少样本梯度更新
@click.option('--fp16', help='Enable mixed-precision training', metavar='BOOL', type=bool, default=True,
              show_default=True)  # 使用混合精度训练
@click.option('--ls', help='Loss scaling', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=1,
              show_default=True)  # 损失放缩
@click.option('--bench', help='Enable cuDNN benchmarking', metavar='BOOL', type=bool, default=True, show_default=True)
# I/O-related options.
@click.option('--status', help='Interval of status prints', metavar='NIMG', type=parse_nimg, default='128Ki',
              show_default=True)
@click.option('--snapshot', help='Interval of network snapshots', metavar='NIMG', type=parse_nimg, default='8Mi',
              show_default=True)
@click.option('--checkpoint', help='Interval of training checkpoints', metavar='NIMG', type=parse_nimg, default='128Mi',
              show_default=True)
@click.option('--seed', help='Random seed', metavar='INT', type=int, default=0, show_default=True)
@click.option('-n', '--dry-run', help='Print training options and exit', is_flag=True)  # 为False时进行训练
def cmdline(outdir, dry_run, **opts):
    """Train diffusion models according to the EDM2 recipe from the paper
    "Analyzing and Improving the Training Dynamics of Diffusion Models".

    Examples:

    \b
    # Train XS-sized model for ImageNet-512 using 8 GPUs
    torchrun --standalone --nproc_per_node=8 train_edm2.py \\
        --outdir=training-runs/00000-edm2-img512-xs \\
        --data=datasets/img512-sd.zip \\
        --preset=edm2-img512-xs \\
        --batch-gpu=32

    \b
    # To resume training, run the same command again.要继续训练，请再次运行相同的命令。
    注意此模型的训练不采取随机丢弃百分之20的样本标签，而是设定总样本数量为N，先使用无条件令cond=False
    训练0.2*N的样本数量，然后使用training_loop()方法中slice_nimg参数额外再训练剩余的0.8N
    """
    # 强制 PyTorch 在创建新的并行进程（例如 DataLoader 的 worker 进程）时，使用更安全、更干净、
    # 与 CUDA 兼容性更好的 'spawn' 方式，而不是 Linux 默认的 fork 方式。
    torch.multiprocessing.set_start_method('spawn')
    # 如果运行环境未设置，为基于环境的分布式初始化设置一些合理的默认值。
    dist.init()
    dist.print0('Setting up training config...')
    c = setup_training_config(**opts)  # 将所有训练中使用的参数封装在一个简易字典中
    print_training_config(run_dir=outdir, c=c)  # 打印训练信息
    if dry_run:
        dist.print0('Dry run; exiting.')
    else:
        launch_training(run_dir=outdir, c=c)  # 训练开始


# ----------------------------------------------------------------------------

if __name__ == "__main__":
    cmdline()

# ----------------------------------------------------------------------------
