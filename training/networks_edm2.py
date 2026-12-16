# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

# The original code in this file has been modified.

"""Improved diffusion model architecture proposed in the paper
"Analyzing and Improving the Training Dynamics of Diffusion Models"."""

import numpy as np
import torch
from torch_utils import persistence
from torch_utils import misc
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Normalize given tensor to unit magnitude with respect to the given
# dimensions. Default = all dimensions except the first.

def normalize(x, dim=None, eps=1e-4):
    """
    将给定的张量归一化为相对于给定维度的单位大小
    默认值=除第一个维度外的所有维度
    Args:
        x: 给定张量[batch, ...]
        dim: 将这些维度合展平为一个一维向量 为一个列表
        eps: 归一化操作防止数值异常的会给分母添加一个小值0.0001

    Returns: 形状与x相同但是完成了归一化操作，即将指的维度的范数归一化至sqrt(d), d为这些维度下所有元素的数量
    """
    if dim is None:
        dim = list(range(1, x.ndim))  # 若没有显示提供归一化维度，默认就是[1, 2, 3,...]
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True,
                                    dtype=torch.float32)  # 相当于将给定维度所有值合并计算其二范数[batch, 1, 1, 1,...]
    norm = torch.add(eps, norm, alpha=np.sqrt(norm.numel() / x.numel()))  # eps + α * norm    α = sqrt(batch/(batch*c*h*w))=1/sqrt(c*h*w)
    return x / norm.to(x.dtype)


# ----------------------------------------------------------------------------
# Upsample or downsample the given tensor with the given filter,
# or keep it as is.

def resample(x, f=[1, 1], mode='keep'):
    """
    使用给定的滤波器对给定的特征图进行上采样或下采样，或保持原样
    Args:
        x: [batch, C, H, W]
        f: 滤波器，默认值就是平均池化
        mode:
            keep: 保持分辨率不变
            down: 下采样
            up: 上采样
    Returns: 特征图
    """
    if mode == 'keep':
        return x  # 保持不变
    f = np.float32(f)
    assert f.ndim == 1 and len(f) % 2 == 0  # 确保滤波器是一维，同时长度可被2整除
    pad = (len(f) - 1) // 2
    f = f / f.sum()  # 滤波器归一化[0.5, 0.5]
    f = np.outer(f, f)[np.newaxis, np.newaxis, :,
        :]  # 构造卷积核[1, 1, len(f), len(f)] pytorch期望卷积核形状为[out_c, in_c, kernel_w, kernel_h]
    f = misc.const_like(x, f)  # 将卷积核转换为tensor类型同时使其精度和其所在的设备与输入x保持一致，并缓存在全局字典中
    c = x.shape[1]  # 获取通道数
    if mode == 'down':
        # 将卷积核形状调整为[C, 1, kernel_w, kernel_h]，同时添加参数group=c使得变为深度可分离卷积
        return torch.nn.functional.conv2d(x, f.tile([c, 1, 1, 1]), groups=c, stride=2, padding=(pad,))
    assert mode == 'up'
    return torch.nn.functional.conv_transpose2d(x, (f * 4).tile([c, 1, 1, 1]), groups=c, stride=2, padding=(pad,))


# ----------------------------------------------------------------------------
# Magnitude-preserving SiLU (Equation 81).

def mp_silu(x):
    """
    TODO: silu(a)/0.596非线性激活函数会使得激活值向量中每个元素的均值增大破坏N(0, 1)的假设
    将被silu非线性激活函数打乱的方差重新归一化至1
    M[silu(a)] ≈ 0.596
    μ[silu(a)] ≈ 0.278
    Args:
        x: 激活值
    Returns:方差为1的激活值
    """
    # return (torch.nn.functional.silu(x) - 0.278) / 0.596
    return torch.nn.functional.silu(x) / 0.596


# ----------------------------------------------------------------------------
# Magnitude-preserving sum (Equation 88).

def mp_sum(a, b, t=0.5):
    """
        [(1 - t) * a + t * b]/sqrt((1 - t) ** 2 + t ** 2) 加权和后进行标准化，
        用作tensor加法拼接部分(残差、条件嵌入等）
    Args:
        a: 运算数值1
        b: 运算数值2
        t: 加权因子
    Returns: 加权求和并归一化后的结果
    """
    return a.lerp(b, t) / np.sqrt((1 - t) ** 2 + t ** 2)


# ----------------------------------------------------------------------------
# Magnitude-preserving concatenation (Equation 103).

def mp_cat(a, b, dim=1, t=0.5):
    """
    用于沿着通道拼接特征图后，保证两者的能量相同同时方差要进行归一化
    equation: sqrt[(Na + Nb) / (1 - t)² + t²] [1 - t/sqrt(Na) * a ⊕ t/sqrt(Nb) * b]
    Args:
        a: [batch, C, H, W]运算数值1
        b: [batch, C, H, W]运算数值2
        dim: 沿着第几个维度进行拼接（默认为第二个维度dim=1，此为通道方向）
        t: 比例因子（实验表明取0.5效果好）
    Returns: 拼接完成后的张量

    """
    Na = a.shape[dim]  # 获取通道数
    Nb = b.shape[dim]
    C = np.sqrt((Na + Nb) / ((1 - t) ** 2 + t ** 2))
    wa = C / np.sqrt(Na) * (1 - t)
    wb = C / np.sqrt(Nb) * t
    return torch.cat([wa * a, wb * b], dim=dim)


# !!!*******************如需移除mpsum与mpcat请使用以下代码*******************
# def mp_sum(a, b, t=0.5):
#     return a.lerp(b, t)
#
#
# def mp_cat(a, b, dim=1, t=0.5):
#     return torch.cat([a, b], dim=dim)
# ----------------------------------------------------------------------------
# Magnitude-preserving Fourier features (Equation 75).

@persistence.persistent_class
class MPFourier(torch.nn.Module):
    def __init__(self, num_channels, bandwidth=1):
        """
        将原低维度位置信息映射到高维傅里叶空间
        bi = sqrt(2) * cos[2Π * (fi*a + φi)]
        Args:
            num_channels: 目标输出特征的维度
            bandwidth: 控制傅里叶基的频率范围，通常称为σ
        """
        super().__init__()
        # 注册傅里叶频率和角度的缓冲区。它们在训练过程中不会被优化，但会随模型一起保存和加载
        self.register_buffer('freqs',
                             2 * np.pi * torch.randn(num_channels) * bandwidth)  # fi: 2Π * N(0, 1) 形状为：[num_channels]
        self.register_buffer('phases', 2 * np.pi * torch.rand(num_channels))  # φi: 2Π * U(0, 1) 形状为：[num_channels]

    def forward(self, x):
        y = x.to(torch.float32)  # 使用单精度
        y = y.ger(self.freqs.to(
            torch.float32))  # [f1 * x, f2 * x, ..., fnum_channels * x]，若x的形状为[batch]那么y的形状就是[batch, num_channels]
        y = y + self.phases.to(torch.float32)  # [f1 * x + φ1 , f2 * x + φ2, ..., fnum_channels * x + φnum_channels]
        y = y.cos() * np.sqrt(2)  # 计算傅里叶投影会使得方差变为0.5所以这里除以1/sqrt(2)以恢复单位方差
        return y.to(x.dtype)  # 恢复到原有精度


# ----------------------------------------------------------------------------
# Magnitude-preserving convolution or fully-connected layer (Equation 47)
# with force weight normalization (Equation 66).

@persistence.persistent_class
class MPConv(torch.nn.Module):
    """
    保持幅值的卷积层或全连接层: 即进行线性变换前后不得改变激活值的激活幅度/标准差（在0均值的情况下）
    采用强制权重归一化，每进入forward都需要神经元向量的幅度也控制到1（工程上直接将整个权重矩阵的方差控制到1）
    """

    def __init__(self, in_channels, out_channels, kernel, center=False, radius_c=0.01, learnable_radius=False):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel: 卷积核大小，若这个为空元组那么这个就将变为一个全连接层
            center: 是否开启权重中心化
        """
        super().__init__()
        self.out_channels = out_channels
        self.weight = torch.nn.Parameter(torch.randn(out_channels, in_channels, *kernel))  # 可学习的卷积核权重参数，采用从N(0, 1)中初始化
        self.center = center
        self.radius_c = radius_c    # 解放自由度的范围的控制参数
        # !!! ************本工作不使用***************
        if learnable_radius:
            self.g = torch.nn.Parameter(torch.zeros(1))     # 解放自由度的范围的可学习参数
        else:
            self.g = None

    def forward(self, x, gain=1):
        """
        归一化卷积/线性层（而其不含有偏置项）的前向传播
        这里使用torch.no_grad()在backward不知道的情况下偷偷修改了权重的值相当于αθ，
        这就让权重神经元向量被控制在单位球面，但是这个做法使得backward计算梯度所针对的权重向量与当前
        真实的权重向量不一致，逻辑上很不好，只不过两者方向相同，长度上略有差异罢了所以可以忽略影响
        如果将权重强制归一化放在参数更新之后执行，会使得代码很复杂，这是工程上的妥协
        Args:
            x: 输入张量[batch, C, H, W]
            gain: 归一化幅度
        """
        # 1. 获取 FP32 副本
        w = self.weight.to(torch.float32)

        # 4. 投影回参数 (Project Back) - 关键步骤
        if self.training:
            with torch.no_grad():
                w_temp = w.clone()
                if self.center:  # 手动开启
                    # 2. 权重中心化 (Weight Centering)
                    # 必须第一步做！确保计算范数时，不包含均值分量
                    w_view = w.view(w.shape[0], -1)
                    mean = w_view.mean(dim=1, keepdim=True)
                    w_centered = w_view - mean
                    w_temp = w_centered.view_as(w)
                self.weight.copy_(normalize(w_temp))

        if self.center:  # 手动开启
            # 2. 权重中心化 (Weight Centering)
            # 必须第一步做！确保计算范数时，不包含均值分量
            w_view = w.view(w.shape[0], -1)
            mean = w_view.mean(dim=1, keepdim=True)
            w_centered = w_view - mean
            w = w_centered.view_as(w)
        # 3. 权重归一化 (Weight Normalization)
        # 对中心化后的权重进行归一化，此时得到的 w 是 0 均值 且 单位范数的
        w = normalize(w)
        # if self.g is not None:  # 在训练后期尝试解放自由度
        #     radius = 1.0 + self.radius_c * torch.tanh(self.g)
        #     w = w * radius
        w = w * (gain / np.sqrt(w[0].numel()))  # 这里相当于将神经元向量范数控制在1使得激活值激活值幅度不变
        w = w.to(x.dtype)
        if w.ndim == 2:  # 就是卷积核为空元组那么这个就是全连接层
            return x @ w.t()
        assert w.ndim == 4  # 卷积层
        return torch.nn.functional.conv2d(x, w, padding=(w.shape[-1] // 2,))  # 特征图尺寸不发生变化


# ----------------------------------------------------------------------------
# U-Net encoder/decoder block with optional self-attention (Figure 21).

@persistence.persistent_class
class Block(torch.nn.Module):
    def __init__(self,
                 in_channels,  # Number of input channels.
                 out_channels,  # Number of output channels.
                 emb_channels,  # Number of embedding channels.条件向量的维度
                 flavor='enc',  # Flavor: 'enc' or 'dec'.充当u-net的编码器/解码器
                 resample_mode='keep',  # Resampling: 'keep', 'up', or 'down'.
                 resample_filter=[1, 1],  # Resampling filter.滤波器
                 attention=False,  # Include self-attention?是否启用注意力
                 center=False,  # 是否开启权重中心化？
                 channels_per_head=64,  # Number of channels per attention head.注意通道数必须可以被头的个数整除
                 dropout=0,  # Dropout probability.
                 res_balance=0.3,  # Balance between main branch (0) and residual branch (1).残差分支所占权重
                 attn_balance=0.3,  # Balance between main branch (0) and self-attention (1).
                 clip_act=256,  # Clip output activations. None = do not clip.对输出值范围做裁剪，为None就是不做裁剪
                 headwise_attn_output_gate=False,
                 elementwise_attn_output_gate=False,
                 ):
        super().__init__()
        self.out_channels = out_channels
        self.flavor = flavor
        self.resample_filter = resample_filter
        self.resample_mode = resample_mode
        self.num_heads = out_channels // channels_per_head if attention else 0  # 注意力头的个数
        self.dropout = dropout
        self.res_balance = res_balance
        self.attn_balance = attn_balance
        self.clip_act = clip_act
        self.headwise_attn_output_gate = headwise_attn_output_gate
        self.elementwise_attn_output_gate = elementwise_attn_output_gate

        self.emb_gain = torch.nn.Parameter(torch.zeros([]))  # 条件嵌入的标量可学习参数
        self.conv_res0 = MPConv(out_channels if flavor == 'enc' else in_channels, out_channels, kernel=[3, 3],
                                center=center, learnable_radius=True)  # 卷积层
        self.emb_linear = MPConv(emb_channels, out_channels, kernel=[])  # 线性层
        self.conv_res1 = MPConv(out_channels, out_channels, kernel=[3, 3], center=center, learnable_radius=True)
        self.conv_skip = MPConv(in_channels, out_channels, kernel=[1, 1]) if in_channels != out_channels else None
        self.attn_qkv = MPConv(out_channels, out_channels * 3, kernel=[1, 1]) if self.num_heads != 0 else None  # Wqkv
        # !!!*******************本工作不使用门控attention*******************
        # 门控O矩阵
        if self.headwise_attn_output_gate and self.attn_qkv is not None:  # 单个标量门控得分调制一个注意力头的完整输出
            self.attn_o = torch.nn.Conv2d(out_channels, self.num_heads, kernel_size=1, bias=True)
            torch.nn.init.zeros_(self.attn_o.weight)   # 将权重初始化为0，偏置初始化为较大值，让sigmoid输出≈1
            torch.nn.init.constant_(self.attn_o.bias, 4.0)
        elif self.elementwise_attn_output_gate and self.attn_qkv is not None:  # 门控得分是与Y维度一致的向量，实现细粒度的逐维度调制
            self.attn_o = torch.nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=True)
            torch.nn.init.zeros_(self.attn_o.weight)  # 将权重初始化为0，偏置初始化为较大值，让sigmoid输出≈1
            torch.nn.init.constant_(self.attn_o.bias, 4.0)
        else:  # 不开启门控
            self.attn_o = None

        self.attn_proj = MPConv(out_channels, out_channels, kernel=[1, 1],
                                center=center) if self.num_heads != 0 else None  # 线性层

    def _attn_gate(self, x):
        w = self.attn_o.weight
        b = self.attn_o.bias
        return F.conv2d(
            x,
            w.to(x.dtype),
            b.to(x.dtype) if b is not None else None,
        )

    def forward(self, x, emb):
        """
        编码/解码器block
        Args:
            x: [batch, C_in, H, W]
            emb: [batch, dim]
        Returns:
        """
        # Main branch.主分支
        x = resample(x, f=self.resample_filter, mode=self.resample_mode)  # 重采样（在主路经上先进行重采样，这样更加符合残差连接的理论）
        if self.flavor == 'enc':
            if self.conv_skip is not None:
                x = self.conv_skip(x)  # 若是编码器则在主路经上多了一个线性变换，将通道数调整为out_channels
            x = normalize(x, dim=1)  # pixel norm沿着通道方向进行像素归一化（并没减均值操作以及可学习参数β与γ）

        # Residual branch.残差分支
        y = self.conv_res0(mp_silu(x))  # 非线性激活 + 卷积特征提取（如果是编码器通道数仍然是out_channels，如果是解码器就将通道数调整到in_channels）
        c = self.emb_linear(emb, gain=self.emb_gain) + 1  # 使用零初始化可学习参数emb_gain控制嵌入层的输出，同时将c的形状调整为[batch, out_channels]
        y = mp_silu(y * c.unsqueeze(2).unsqueeze(3).to(
            y.dtype))  # c的形状调整为[batch, out_channels, 1, 1]，可以看出上一步将c初始化为全一的二维tensor的作用就是保证初始状态条件信息不注入网络
        if self.training and self.dropout != 0:
            y = torch.nn.functional.dropout(y, p=self.dropout)  # 使用dropout防止过拟合
        y = self.conv_res1(y)  # 卷积（通道数不变）

        # Connect the branches.
        if self.flavor == 'dec' and self.conv_skip is not None:
            x = self.conv_skip(x)  # 如果是解码器在主路经上需要将通道数调整到out_channels
        x = mp_sum(x, y, t=self.res_balance)  # 保激活值相加

        # Self-attention.
        # Note: torch.nn.functional.scaled_dot_product_attention() could be used here,可以在这里使用
        # but we haven't done sufficient testing to verify that it produces identical results.
        if self.num_heads != 0:
            y = self.attn_qkv(x)   # 得到QKV三个矩阵
            # ==================== 新增：门控机制 ====================
            if self.headwise_attn_output_gate:  # 单个标量门控得分调制一个注意力头的完整输出
                gate_score = self._attn_gate(x)
                # gate_score = wo(x)  # 获取headwise级激活O: [B, head, H, W]
                gate_score = gate_score.reshape(gate_score.shape[0], self.num_heads, 1, -1)     # [batch, heads, 1, h*w]用于后续广播
            elif self.elementwise_attn_output_gate:  # 门控得分是与Y维度一致的向量，实现细粒度的逐维度调制
                gate_score = self._attn_gate(x)
                # gate_score = wo(x)  # 获取elementwise级激活O: [B, out_channels, H, W]
                gate_score = gate_score.reshape(gate_score.shape[0], self.num_heads, -1, y.shape[2] * y.shape[3])  # [batch, heads, out_channels//heads, h*w]用于后续广播
            else:  # 不使用门控
                gate_score = None
            # ========================================================

            y = y.reshape(y.shape[0], self.num_heads, -1, 3,
                          y.shape[2] * y.shape[3])  # [batch, heads, c_in/heads, 3, h*w]
            q, k, v = normalize(y, dim=2).unbind(3)  # pixel norm & split   # 沿着通道方向像素归一化并沿着3的方向分割出QKV三个矩阵
            w = torch.einsum('nhcq,nhck->nhqk', q, k / np.sqrt(q.shape[2])).softmax(dim=3)
            y = torch.einsum('nhqk,nhck->nhcq', w, v)

            # ==================== 新增：门控机制 ====================
            if gate_score is not None:
                # 门控：动态控制注意力分支的强度
                y = y * torch.sigmoid(gate_score)
            # ========================================================

            y = self.attn_proj(y.reshape(*x.shape))
            x = mp_sum(x, y, t=self.attn_balance)

        # Clip activations.
        if self.clip_act is not None:  # 激活值裁剪防止数值爆炸
            x = x.clip_(-self.clip_act, self.clip_act)
        return x


# ----------------------------------------------------------------------------
# EDM2 U-Net model (Figure 21).

@persistence.persistent_class
class UNet(torch.nn.Module):
    def __init__(self,
                 img_resolution,  # Image resolution.图像分辨率
                 img_channels,  # Image channels.图像通道数
                 label_dim,  # Class label dimensionality. 0 = unconditional.条件嵌入向量的维度，0为无条件
                 augment_dim=None,  # 数据增强标签维度. None为不使用数据增强
                 model_channels=192,  # Base multiplier for the number of channels.u-net的基本通道数
                 channel_mult=[2, 2, 2],
                 # TODO: ！！！若需要调整u-net的层数与分辨率修改这里;Per-resolution multipliers for the number of channels.编码器/解码器分别进行四次重采样，每个分辨率下通道的乘数
                 channel_mult_noise=None,
                 # Multiplier for noise embedding dimensionality. None = select based on channel_mult.噪声嵌入维度的乘数。None = 根据通道倍数进行选择
                 channel_mult_emb=None,
                 # Multiplier for final embedding dimensionality. None = select based on channel_mult.类别嵌入维度的乘数。None = 根据通道倍数进行选择。
                 num_blocks=3,  # TODO: ！！！Number of residual blocks per resolution.每个分辨率下残差块的数量
                 attn_resolutions=[16],  # TODO: ！！！List of resolutions with self-attention.在哪些分辨率下启用注意力
                 center_resolutions=[32, 16, 8],  # 在哪些分辨率下启动权重中心化
                 headwise_attn_output_gate=False,
                 elementwise_attn_output_gate=False,
                 label_balance=0.5,  # Balance between noise embedding (0) and class embedding (1).噪声向量与类别向量相加合并时前面的权重
                 augment_balance=0.3,  # TODO: 噪声与类别混合信号与数据增强信息信号混合时前面的比例，未经过网格搜索未必最优
                 concat_balance=0.5,  # Balance between skip connections (0) and main path (1).跳跃连接的权重
                 **block_kwargs,  # Arguments for Block.
                 ):
        super().__init__()
        cblock = [model_channels * x for x in channel_mult]  # 每层的通道数
        cnoise = model_channels * channel_mult_noise if channel_mult_noise is not None else cblock[0]  # 时间步/噪声的维度与u-net网络第一层通道数相同
        cemb = model_channels * channel_mult_emb if channel_mult_emb is not None else max(cblock)  # 文本条件信息的维度与u-net最高通道数相同
        self.label_balance = label_balance
        self.augment_balance = augment_balance
        self.concat_balance = concat_balance
        self.out_gain = torch.nn.Parameter(torch.zeros([]))  # 可学习的输出增益，初始化为0保证训练起始阶段网络输出就是C_skip * x

        # Embedding.
        self.emb_fourier = MPFourier(cnoise)  # 将标量时间步/噪声等级信息投影到高维傅里叶空间维度与基础通道数相同
        self.emb_noise = MPConv(cnoise, cemb, kernel=[])  # 线性层：将时间步信息从傅里叶空间调整到cemb维度
        self.emb_label = MPConv(label_dim, cemb, kernel=[]) if label_dim != 0 else None  # 线性层将条件信息也投影到cemb维度
        self.augment_dim = augment_dim
        self.map_augment = MPConv(augment_dim, cemb, kernel=[]) if augment_dim is not None else None  # 线性层将数据增强信息也投影到cemb维度

        # Encoder.
        self.enc = torch.nn.ModuleDict()  # 创建一个map容器，内部为u-net的编码器block
        cout = img_channels + 1  # 输入图像需要沿着通道方向拼接一个恒为1的特征图，卷积核也需要多出一个通道来代替偏置项的作用
        for level, channels in enumerate(cblock):  # 遍历每一层（edm2论文中共有四层，每层四个block）
            res = img_resolution >> level  # 获取当前层的分辨率，右移level位实现
            if level == 0:  # 网络入口（一个In和3个Enc）
                cin = cout
                cout = channels
                self.enc[f'{res}x{res}_conv'] = MPConv(cin, cout, kernel=[3, 3])  # In模块
            else:  # 编码器后续层的入口（进行下采样）
                self.enc[f'{res}x{res}_down'] = Block(cout, cout, cemb, flavor='enc', resample_mode='down',
                                                      **block_kwargs)
            for idx in range(num_blocks):  # 为后续的几个残差模块，仅做特征提取
                cin = cout
                cout = channels
                self.enc[f'{res}x{res}_block{idx}'] = Block(cin, cout, cemb, flavor='enc',
                                                            attention=(res in attn_resolutions),
                                                            center=(res in center_resolutions),
                                                            headwise_attn_output_gate=headwise_attn_output_gate,
                                                            elementwise_attn_output_gate=elementwise_attn_output_gate,
                                                            **block_kwargs)

        # Decoder.
        self.dec = torch.nn.ModuleDict()  # 装解码器模块的map容器
        skips = [block.out_channels for block in self.enc.values()]  # 获取编码器的每个block的输出的特征图的通道数，用于跳跃连接
        for level, channels in reversed(list(enumerate(cblock))):  # 反向遍历每一层
            res = img_resolution >> level  # 获取本层的分辨率
            if level == len(cblock) - 1:  # 若是最底层需要进行两次特征提取（第二次不需要进行注意力）
                self.dec[f'{res}x{res}_in0'] = Block(cout, cout, cemb, flavor='dec', attention=True, center=True,
                                                     **block_kwargs)
                self.dec[f'{res}x{res}_in1'] = Block(cout, cout, cemb, flavor='dec', **block_kwargs)
            else:  # 不是最底层就进行上采样
                self.dec[f'{res}x{res}_up'] = Block(cout, cout, cemb, flavor='dec', resample_mode='up', **block_kwargs)
            for idx in range(num_blocks + 1):  # 解码器后续有四个block都需要进行跳跃连接
                cin = cout + skips.pop()  # 输入通道数由当前解码器通道数+跳跃连接来的特征图通道数
                cout = channels
                # attn_song = (idx == num_blocks and res in attn_resolutions)     # songunet的做法：在解码器对应的层数的最后一个block才进行注意力机制
                # attn = (res in attn_resolutions)
                attn = (res in attn_resolutions) if num_blocks != 4 else (idx == num_blocks and res in attn_resolutions)
                self.dec[f'{res}x{res}_block{idx}'] = Block(cin, cout, cemb, flavor='dec',
                                                            attention=attn,
                                                            center=(res in center_resolutions),
                                                            headwise_attn_output_gate=headwise_attn_output_gate,
                                                            elementwise_attn_output_gate=elementwise_attn_output_gate,
                                                            **block_kwargs)
        self.out_conv = MPConv(cout, img_channels, kernel=[3, 3])  # 投影回原图像的通道数

    def forward(self, x, noise_labels, class_labels, augment_labels):
        """
        Args:
            x: [batch, C, H, W]可能是潜变量
            noise_labels: [batch]噪声条件信息
            class_labels: [batch, class_nums]类别条件信息（独热码）
            augment_labels: [batch, 9]数据增强信息向量
        """

        # ----------------------------------------Embedding.嵌入层处理----------------------------------------
        emb = self.emb_noise(self.emb_fourier(noise_labels))  # 将标量噪声/时间步信息先投影至高维傅里叶空间然后由线性层投影至u-net底层的通道数维度
        if self.emb_label is not None:  # 若有条件信息输入那么将条件独热码*sqrt(class_nums)恢复至单位激活幅度，然后也投影至与u-net底层通道数相同的维度，最后与噪声调剂信息进行保幅值相加
            emb = mp_sum(emb, self.emb_label(class_labels * np.sqrt(class_labels.shape[1])), t=self.label_balance)
        # 如果启用了数据增强进入此分支
        if self.map_augment is not None:
            # 训练时必须提供数据增强信息向量
            if augment_labels is not None:
                augment_labels.to(emb.dtype)    # 调整数据类型
                # 此处要计算数据增强信息向量的rms值的期望，并将其归一化
                # 期望计算：此处Aprob=0.12(cifar-10)/0.15(FFHQ&AFHQv2)
                # M[a]² = [0.5 + Aprob * (0.5 + 1 + 0.5 + 1.5 + 0.5 + 0.5 + 1 + 1)] / 9 = [0.5 + Aprob * 6.5] / 9 = 0.142(Aprob=0.12)/0.164(Aprob=0.15)
                # 开方之后得0.377(Aprob=0.12)/0.405(Aprob=0.15)
                # 那么最终的缩放因子就是2.652(Aprob=0.12)/2.469(Aprob=0.15)
                mp_augment_labels = self.map_augment(
                    augment_labels * 2.652)  # TODO: 在cifar-10时缩放因子为2.652，在FFHQ&AFHQv2时缩放因子为2.469
            else:
                # 在执行采样时输入数据增强信息向量全为0
                augment_labels = torch.zeros(
                    x.shape[0],
                    self.augment_dim,
                    device=emb.device,
                    dtype=emb.dtype
                )
                mp_augment_labels = self.map_augment(augment_labels)
            emb = mp_sum(emb, mp_augment_labels, t=self.augment_balance)
        emb = mp_silu(emb)  # 保幅值非线性激活
        # ----------------------------------------Embedding.嵌入层处理----------------------------------------

        # ----------------------------------------------------Encoder.----------------------------------------------------
        x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)  # 在通道维度上拼接一个恒为1的特征图[batch, c+1, h, w]
        skips = []
        for name, block in self.enc.items():
            x = block(x) if 'conv' in name else block(x, emb)  # In模块不需要进行条件注入
            skips.append(x)
        # ----------------------------------------------------Encoder.----------------------------------------------------

        # ----------------------------------------------------Decoder.----------------------------------------------------
        for name, block in self.dec.items():
            if 'block' in name:
                x = mp_cat(x, skips.pop(), t=self.concat_balance)
            x = block(x, emb)
        x = self.out_conv(x, gain=self.out_gain)
        return x
    # ----------------------------------------------------Decoder.----------------------------------------------------


# ----------------------------------------------------------------------------
# Preconditioning and uncertainty estimation.


@persistence.persistent_class
class Precond(torch.nn.Module):
    def __init__(self,
                 img_resolution,  # Image resolution.
                 img_channels,  # Image channels.
                 label_dim,  # Class label dimensionality. 0 = unconditional.
                 augment_dim=None,  # 数据增强标签维度. None = no augmentation.
                 use_fp16=True,  # Run the model at FP16 precision?是否以半精度运行模型
                 sigma_data=0.5,  # Expected standard deviation of the training data.估计训练数据的σdata是多少？
                 logvar_channels=128,  # Intermediate dimensionality for uncertainty estimation.不确定性σ投影的傅里叶维度
                 **unet_kwargs,  # Keyword arguments for UNet.
                 ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim  # 若为无条件此值为0
        self.use_fp16 = use_fp16
        self.sigma_data = sigma_data
        self.unet = UNet(img_resolution=img_resolution, img_channels=img_channels, label_dim=label_dim, augment_dim=augment_dim, **unet_kwargs)
        self.logvar_fourier = MPFourier(logvar_channels)  # 激活值保持的傅里叶投影层
        self.logvar_linear = MPConv(logvar_channels, 1, kernel=[])  # 线性层

    def set_radius_trainable(self, trainable=True):
        count = 0
        # 用于开启参数g的方法
        for module in self.modules():
            if isinstance(module, MPConv):
                if module.g is not None:
                    module.g.requires_grad_(trainable)
                    count += 1
                    # if trainable:
                    #     module.g.data.normal_(0, 1e-4)  # 开启瞬间加一个扰动
        return count

    def set_logvar_trainable(self, trainable=True):
        # 用于冻结/开启多任务学习参数
        for p in self.logvar_fourier.parameters():
            p.requires_grad_(trainable)

        for p in self.logvar_linear.parameters():
            p.requires_grad_(trainable)

    def forward(self, x, sigma, class_labels=None, force_fp32=False, return_logvar=False, augment_labels=None, **unet_kwargs):
        x = x.to(torch.float32)  # 单精度[batch, C, H, W]
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)  # 方便广播[batch, 1, 1, 1]

        # 没有给出类别数量就是None，没有传入类别信息就是全0（无条件），否则就是[batch, label_dim]
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim],
                                                                    device=x.device) if class_labels is None else class_labels.to(
            torch.float32).reshape(-1, self.label_dim)

        # 若x在GPU上同时开启半精度，否则使用单精度
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        # Preconditioning weights.D(x; σ) = C_skip*x + C_out*Fθ(C_in*x; C_noise)
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.flatten().log() / 4  # C_noise后续需要传入傅里叶映射器所以先将形状恢复为[batch]

        # Run the model.
        x_in = (c_in * x).to(dtype)
        F_x = self.unet(x_in, c_noise, class_labels, augment_labels, **unet_kwargs)
        D_x = c_skip * x + c_out * F_x.to(torch.float32)  # 得到噪声预测器神经网络

        # Estimate uncertainty if requested.
        # 使用多任务学习思想让网络输出均值和方差，损失函数修改为极大似然分布那么这会强制让
        #  某些拟合效果很差的噪声等级σi输出的不确定性（就是logvar）提升（若不提升似然会下降）
        # 这样就可以动态降低此噪声等级下的loss值，防止优化器专注优化拟合程度困难的噪声。
        if return_logvar:
            logvar = self.logvar_linear(self.logvar_fourier(c_noise)).reshape(-1, 1, 1, 1)
            return D_x, logvar  # u(sigma) in Equation 21 后续将作为loss中两个重要值参与优化
        return D_x

# ----------------------------------------------------------------------------
