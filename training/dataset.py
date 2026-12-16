# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Streaming images and labels from datasets created with dataset_tool.py."""

import os
import numpy as np
import zipfile
import PIL.Image
import json
import torch
import dnnlib

try:
    import pyspng
except ImportError:
    pyspng = None


# ----------------------------------------------------------------------------
# Abstract base class for datasets.
# 注意若use_labels=False那么标签就是[N, 0]即为空，而且后续转换为tensor之后依然是这个形状
# 使用数据加载器取出一个batch得到的依然是[batch, 0]

class Dataset(torch.utils.data.Dataset):
    def __init__(self,
                 name,  # Name of the dataset.数据集名称
                 raw_shape,  # Shape of the raw image data (NCHW).数据集原始形状[N, C, H, W]
                 use_labels=True,  # Enable conditioning labels? False = label dimension is zero.是否使用类别标签
                 max_size=None,  # Artificially limit the size of the dataset. None = no limit. Applied before xflip.添加限制数据集大小的参数
                 xflip=False,  # Artificially double the size of the dataset via x-flips. Applied after max_size.使用水平反转使得数据集数量翻倍
                 random_seed=0,  # Random seed to use when applying max_size.随机种子确保每次使用限制数据集大小时获得相同的子集
                 cache=False,  # Cache images in CPU memory?是否启用图像缓存
                 ):
        self._name = name
        self._raw_shape = list(raw_shape)
        self._use_labels = use_labels
        self._cache = cache
        self._cached_images = dict()  # {raw_idx: np.ndarray, ...}启用图像缓存后将图像样本缓存在字典样本中，可以减少IO操作的时间
        self._raw_labels = None
        self._label_shape = None

        # Apply max_size.对数据集进行裁剪
        self._raw_idx = np.arange(self._raw_shape[0], dtype=np.int64)   # 索引列表[N]，还存在一个样本列表和对应的标签列表，而这个列表存放的就是对应的索引
        if (max_size is not None) and (self._raw_idx.size > max_size):  # 若开启限制且限制数量< N则对数据集进行裁剪
            np.random.RandomState(random_seed % (1 << 31)).shuffle(self._raw_idx)   # 打乱索引列表顺序
            self._raw_idx = np.sort(self._raw_idx[:max_size])   # 切片并重新排序（同一个随机种子得到的结果相同）

        # Apply xflip.应用水平反转
        self._xflip = np.zeros(self._raw_idx.size, dtype=np.uint8)  # 标志位0代表不反转，1代表反转
        if xflip:
            self._raw_idx = np.tile(self._raw_idx, 2)   # 索引翻倍
            self._xflip = np.concatenate([self._xflip, np.ones_like(self._xflip)])  # 后面一组反转

    def _get_raw_labels(self):
        """
        为类属性 self._raw_labels（原始标量类别标签）赋值
        Returns:self._raw_labels的内容
        """
        if self._raw_labels is None:
            self._raw_labels = self._load_raw_labels() if self._use_labels else None    # 若开启类别标签就获取类别标签
            if self._raw_labels is None:    # 没有获取到或者不开启将将其设为[N, 0]形状的列表
                self._raw_labels = np.zeros([self._raw_shape[0], 0], dtype=np.float32)
            assert isinstance(self._raw_labels, np.ndarray)     # 确保为np类型后续要转为tensor类型放入GPU
            assert self._raw_labels.shape[0] == self._raw_shape[0]      # 确保数量与数据集数量相同
            assert self._raw_labels.dtype in [np.float32, np.int64]     # 确保标签的精度是单精度（独热码）或者64位整型（标签）
            if self._raw_labels.dtype == np.int64:  # 确保64位整型一定是标签
                assert self._raw_labels.ndim == 1
                assert np.all(self._raw_labels >= 0)    # 所有元素大于0
        return self._raw_labels

    def close(self):  # to be overridden by subclass
        pass

    def _load_raw_image(self, raw_idx):  # to be overridden by subclass IO加载原始图像数据方法接口
        raise NotImplementedError

    def _load_raw_labels(self):  # to be overridden by subclass IO加载原始标签数据方法接口
        raise NotImplementedError

    def __getstate__(self):
        return dict(self.__dict__, _raw_labels=None)

    def __del__(self):
        try:
            self.close()
        except:
            pass

    def __len__(self):
        return self._raw_idx.size

    def __getitem__(self, idx):
        """
        根据索引获取增强后的图像和对应的类别索引独热码
        Args:
            idx: 索引
        Returns: 增强后的图像和对应的类别索引独热码
        """
        raw_idx = self._raw_idx[idx]    # 获取原始图像/标签列表的索引
        image = self._cached_images.get(raw_idx, None)  # 先试图从字典容器的缓存数据中查找，没有就返回None
        if image is None:   # 若还没有缓存，就进行IO操作读取这个图像
            image = self._load_raw_image(raw_idx)
            if self._cache:     # 若开启缓存，就将图像数据放入缓存
                self._cached_images[raw_idx] = image
        assert isinstance(image, np.ndarray)    # 确保得到的样本数据类型为np
        assert list(image.shape) == self._raw_shape[1:]     # 确保读取到的数据与要求数据形状相同
        if self._xflip[idx]:    # 若此样本的反转标志位为1，进行反转
            assert image.ndim == 3  # CHW
            image = image[:, :, ::-1]
        return image.copy(), self.get_label(idx)

    def get_label(self, idx):
        """
        根据dataloader索引获取对应的图像类别独热码
        Args:
            idx: 索引
        Returns:类别标签的独热码
        """
        label = self._get_raw_labels()[self._raw_idx[idx]]
        if label.dtype == np.int64:     # 不是独热码才需要转换
            onehot = np.zeros(self.label_shape, dtype=np.float32)
            onehot[label] = 1
            label = onehot
        return label.copy()

    def get_details(self, idx):
        """
        查看某个样本的反转标志位和标签信息
        Args:
            idx: 索引
        Returns: 字典封装的信息
        """
        d = dnnlib.EasyDict()
        d.raw_idx = int(self._raw_idx[idx])
        d.xflip = (int(self._xflip[idx]) != 0)
        d.raw_label = self._get_raw_labels()[d.raw_idx].copy()
        return d

    @property
    def name(self):     # 获取数据集名称
        return self._name

    @property
    def image_shape(self):  # [CHW]     # 获取每个样本的形状 [C, H, W]
        return list(self._raw_shape[1:])

    @property
    def num_channels(self):     # 获取图像的通道数
        assert len(self.image_shape) == 3  # CHW
        return self.image_shape[0]

    @property
    def resolution(self):       # 获取图像的分辨率
        assert len(self.image_shape) == 3  # CHW
        assert self.image_shape[1] == self.image_shape[2]
        return self.image_shape[1]

    @property
    def label_shape(self):      # 获取类别数量+1
        """
        获取标签的形状：此处接收两种标签，1.类别标签形状为[class_num] 2.[seq, dim]/[C, H, W]此时代表条件为文本或图像
        Returns: 类别标签[class_num]；文本/图像标签[seq, dim]/[C, H, W]。！！！但最重要的如没有开启标签这个就是[0]
        """
        if self._label_shape is None:
            raw_labels = self._get_raw_labels()
            if raw_labels.dtype == np.int64:
                self._label_shape = [int(np.max(raw_labels)) + 1]
            else:
                self._label_shape = raw_labels.shape[1:]
        return list(self._label_shape)

    @property
    def label_dim(self):
        assert len(self.label_shape) == 1
        return self.label_shape[0]

    @property
    def has_labels(self):
        return any(x != 0 for x in self.label_shape)

    @property
    def has_onehot_labels(self):
        return self._get_raw_labels().dtype == np.int64


# ----------------------------------------------------------------------------
# Dataset subclass that loads images recursively from the specified directory
# or ZIP file.

class ImageFolderDataset(Dataset):
    def __init__(self,
                 path,  # Path to directory or zip.
                 resolution=None,  # Ensure specific resolution, None = anything goes.
                 **super_kwargs,  # Additional arguments for the Dataset base class.
                 ):
        """
        @param path: 数据集路径
        @param resolution: 分辨率
        @param super_kwargs: 收集所有额外的关键字参数（如 max_size, xflip, use_labels 等）
                                这些参数最终会传递给基类 Dataset 的 __init__ 方法
        """
        self._path = path
        self._zipfile = None

        if os.path.isdir(self._path):
            self._type = 'dir'
            # 获取所有样本的相对路径（以self._path为root的相对路径）放入Set集合中
            self._all_fnames = {os.path.relpath(os.path.join(root, fname), start=self._path) for root, _dirs, files in
                                os.walk(self._path) for fname in files}
        elif self._file_ext(self._path) == '.zip':
            self._type = 'zip'
            # 获取一个zip数据集文件内部样本相对路径（以.zip文件为root的相对路径）放入Set容器中
            self._all_fnames = set(self._get_zipfile().namelist())
        else:
            raise IOError('Path must point to a directory or zip')

        # 样本过滤：筛选出.npy文件以及图像文件扩展名及其对应的图像格式的文件放入图像样本容器中self._image_fnames，
        # 这个相对于图像列表，后续可以根据名称直接获取到对应的图像数据
        PIL.Image.init()
        supported_ext = PIL.Image.EXTENSION.keys() | {'.npy'}
        self._image_fnames = sorted(fname for fname in self._all_fnames if self._file_ext(fname) in supported_ext)
        if len(self._image_fnames) == 0:
            raise IOError('No image files found in the specified path')

        name = os.path.splitext(os.path.basename(self._path))[0]    # 获取样本所在文件夹的名称（数据集名称）
        raw_shape = [len(self._image_fnames)] + list(self._load_raw_image(0).shape)  # 获取数据集样本的形状[N, C, H, W]
        if resolution is not None and (raw_shape[2] != resolution or raw_shape[3] != resolution):
            # 验证数据集样本形状与要求形状相同
            raise IOError('Image files do not match the specified resolution')
        super().__init__(name=name, raw_shape=raw_shape, **super_kwargs)

    @staticmethod
    def _file_ext(fname):
        """
        获取文件扩展名，推测应该类似于data/dataset_name/n/img_name.xxx
        这里输入的fname应该是n/img_name.xxx
        Args:
            fname: 文件相对路径
        Returns: 文件扩展名
        """
        return os.path.splitext(fname)[1].lower()

    def _get_zipfile(self):
        """
        获取.zip文件下所有文件的相对路径
        Returns: 相对路径列表
        """
        assert self._type == 'zip'
        if self._zipfile is None:
            self._zipfile = zipfile.ZipFile(self._path)
        return self._zipfile

    def _open_file(self, fname):
        """
        根据文件相对路径，拼接根路径后获取此文件的句柄
        Args:
            fname: 文件相对路径
        Returns: 对应的文件句柄
        """
        if self._type == 'dir':
            return open(os.path.join(self._path, fname), 'rb')
        if self._type == 'zip':
            return self._get_zipfile().open(fname, 'r')
        return None

    def close(self):
        # 用于关闭zip文件的句柄
        try:
            if self._zipfile is not None:
                self._zipfile.close()
        finally:
            self._zipfile = None

    def __getstate__(self):
        return dict(super().__getstate__(), _zipfile=None)

    def _load_raw_image(self, raw_idx):
        """
        根据真实索引加载图像
        @param raw_idx: 索引
        @return: [C, H, W]np类型图像数据
        """
        fname = self._image_fnames[raw_idx]     # 获取相对路径
        ext = self._file_ext(fname)     # 获取扩展名
        with self._open_file(fname) as f:       # 打开文件
            # 对应不同文件类型的图像都处理为[C, H, W]形状，使用reshape的原因是防止单通道的[H, W]这种。
            if ext == '.npy':
                image = np.load(f)
                image = image.reshape(-1, *image.shape[-2:])
            elif ext == '.png' and pyspng is not None:
                image = pyspng.load(f.read())
                image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)
            else:
                image = np.array(PIL.Image.open(f))
                image = image.reshape(*image.shape[:2], -1).transpose(2, 0, 1)
        return image

    def _load_raw_labels(self):
        """
        获取文件夹内的dataset.json文件得到每个图像样本对应的类别信息
        json的结构如下
        {
            "labels": [
                ["00000/img00000000.png",6],
                ["00000/img00000001.png",9],
                ... repeated for every image in the datase
                ["00049/img00049999.png",1]
            ]
        }
        Returns: 类别信息列表。例如[1, 2, 4, 0,..., 3] np类型
        """
        fname = 'dataset.json'
        if fname not in self._all_fnames:
            return None
        with self._open_file(fname) as f:
            labels = json.load(f)['labels']     # 标签列表
        if labels is None:
            return None
        labels = dict(labels)   # 调整结构为dict
        labels = [labels[fname.replace('\\', '/')] for fname in self._image_fnames]     # 获取最终的标签列表
        labels = np.array(labels)   # 调整为np格式
        labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])
        return labels

# ----------------------------------------------------------------------------
