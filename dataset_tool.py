# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Tool for creating ZIP/PNG based datasets."""

from collections.abc import Iterator
from dataclasses import dataclass
import functools
import io
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Callable, Optional, Tuple, Union
import click
import numpy as np
import PIL.Image
import torch
from tqdm import tqdm

from training.encoders import StabilityVAEEncoder


# ----------------------------------------------------------------------------

@dataclass
class ImageEntry:
    img: np.ndarray
    label: Optional[int]


# ----------------------------------------------------------------------------
# Parse a 'M,N' or 'MxN' integer tuple.
# Example: '4x2' returns (4,2)

def parse_tuple(s: str) -> Tuple[int, int]:
    m = re.match(r'^(\d+)[x,](\d+)$', s)
    if m:
        return int(m.group(1)), int(m.group(2))
    raise click.ClickException(f'cannot parse tuple {s}')


# ----------------------------------------------------------------------------

def maybe_min(a: int, b: Optional[int]) -> int:
    if b is not None:
        return min(a, b)
    return a


# ----------------------------------------------------------------------------

def file_ext(name: Union[str, Path]) -> str:
    return str(name).split('.')[-1]


# ----------------------------------------------------------------------------

def is_image_ext(fname: Union[str, Path]) -> bool:
    ext = file_ext(fname).lower()
    return f'.{ext}' in PIL.Image.EXTENSION


# ----------------------------------------------------------------------------

def open_image_folder(source_dir, *, max_images: Optional[int]) -> tuple[int, Iterator[ImageEntry]]:
    """
    从指定文件夹中加载图片数据集
    Args:
        source_dir:数据集路径
        max_images:
    Returns: 实际会返回的图片数量，迭代器
    """
    input_images = []

    def _recurse_dirs(root: str):  # workaround Path().rglob() slowness
        with os.scandir(root) as it:
            for e in it:
                if e.is_file():
                    input_images.append(os.path.join(root, e.name))
                elif e.is_dir():
                    _recurse_dirs(os.path.join(root, e.name))

    _recurse_dirs(source_dir)
    input_images = sorted([f for f in input_images if is_image_ext(f)])

    arch_fnames = {fname: os.path.relpath(fname, source_dir).replace('\\', '/') for fname in input_images}
    max_idx = maybe_min(len(input_images), max_images)

    # Load labels.
    labels = dict()
    meta_fname = os.path.join(source_dir, 'dataset.json')
    if os.path.isfile(meta_fname):
        with open(meta_fname, 'r') as file:
            data = json.load(file)['labels']
            if data is not None:
                labels = {x[0]: x[1] for x in data}

    # No labels available => determine from top-level directory names.
    if len(labels) == 0:
        toplevel_names = {arch_fname: arch_fname.split('/')[0] if '/' in arch_fname else '' for arch_fname in
                          arch_fnames.values()}
        toplevel_indices = {toplevel_name: idx for idx, toplevel_name in
                            enumerate(sorted(set(toplevel_names.values())))}
        if len(toplevel_indices) > 1:
            labels = {arch_fname: toplevel_indices[toplevel_name] for arch_fname, toplevel_name in
                      toplevel_names.items()}

    def iterate_images():
        for idx, fname in enumerate(input_images):
            img = np.array(PIL.Image.open(fname).convert('RGB'))
            yield ImageEntry(img=img, label=labels.get(arch_fnames[fname]))
            if idx >= max_idx - 1:
                break

    return max_idx, iterate_images()


# ----------------------------------------------------------------------------

def open_image_zip(source, *, max_images: Optional[int]) -> tuple[int, Iterator[ImageEntry]]:
    """
    从指定Zip文件中加载图片数据集
    Args:
        source: 数据集路径
        max_images:
    Returns: 实际会返回的图片数量，迭代器
    """
    with zipfile.ZipFile(source, mode='r') as z:
        input_images = [str(f) for f in sorted(z.namelist()) if is_image_ext(f)]
        max_idx = maybe_min(len(input_images), max_images)

        # Load labels.
        labels = dict()
        if 'dataset.json' in z.namelist():
            with z.open('dataset.json', 'r') as file:
                data = json.load(file)['labels']
                if data is not None:
                    labels = {x[0]: x[1] for x in data}

    def iterate_images():
        with zipfile.ZipFile(source, mode='r') as z:
            for idx, fname in enumerate(input_images):
                with z.open(fname, 'r') as file:
                    img = np.array(PIL.Image.open(file).convert('RGB'))
                yield ImageEntry(img=img, label=labels.get(fname))
                if idx >= max_idx - 1:
                    break

    return max_idx, iterate_images()


# ----------------------------------------------------------------------------

def make_transform(
        transform: Optional[str],
        output_width: Optional[int],
        output_height: Optional[int]
) -> Callable[[np.ndarray], Optional[np.ndarray]]:
    """
    数据增强
    @param transform: 裁剪方式
    @param output_width: 目标尺寸的宽度
    @param output_height: 目标尺寸的高度
    @return: 指定裁剪方式的方法
    """

    def scale(width, height, img):
        """
        裁剪方式一：直接使用Lanczos 滤波器，被认为是 PIL 库中用于高质量图像缩放的最佳选择之一
        @param width: 目标宽度
        @param height: 目标高度
        @param img: 输入图像 [H, W, C]
        @return: 重采样后的图像类型仍然是np
        """
        w = img.shape[1]
        h = img.shape[0]
        if width == w and height == h:
            return img
        img = PIL.Image.fromarray(img, 'RGB')  # TODO: 若使用灰度图删去 'RGB' 参数
        ww = width if width is not None else w
        hh = height if height is not None else h
        # 将图像重采样至目标尺寸或者保持不变，使用的滤波方法为Lanczos 滤波器，被认为是 PIL 库中用于高质量图像缩放的最佳选择之一
        img = img.resize((ww, hh), PIL.Image.Resampling.LANCZOS)
        return np.array(img)

    def center_crop(width, height, img):
        """
        裁剪方式二：先将图像中心裁剪（取最短边）为矩形，然后再使用Lanczos 滤波器重采样至目标尺寸
        @param width: 目标宽度
        @param height: 目标高度
        @param img: 输入图像 [H, W, C]
        @return: 重采样后的图像类型仍然是np
        """
        crop = np.min(img.shape[:2])  # 获取最短边
        img = img[(img.shape[0] - crop) // 2: (img.shape[0] + crop) // 2,
              (img.shape[1] - crop) // 2: (img.shape[1] + crop) // 2]   # 裁剪为矩形
        img = PIL.Image.fromarray(img, 'RGB')
        # 将图像重采样至目标尺寸或者保持不变，使用的滤波方法为Lanczos 滤波器，被认为是 PIL 库中用于高质量图像缩放的最佳选择之一
        img = img.resize((width, height), PIL.Image.Resampling.LANCZOS)
        return np.array(img)

    def center_crop_wide(width, height, img):
        """
        裁剪方式三：将一个可能很宽的图像，通过裁剪、缩放，最终放置在一个正方形 (width, width) 的画布上
        @param width: 目标宽度
        @param height: 目标高度
        @param img: 输入图像 [H, W, C]
        @return: [W, W, C]的矩形，但是[H, W, C]部分为真实的图像数据
        """
        ch = int(np.round(width * img.shape[0] / img.shape[1]))
        if img.shape[1] < width or ch < height:
            return None

        img = img[(img.shape[0] - ch) // 2: (img.shape[0] + ch) // 2]
        img = PIL.Image.fromarray(img, 'RGB')
        img = img.resize((width, height), PIL.Image.Resampling.LANCZOS)
        img = np.array(img)

        canvas = np.zeros([width, width, 3], dtype=np.uint8)
        canvas[(width - height) // 2: (width + height) // 2, :] = img
        return canvas

    def center_crop_imagenet(image_size: int, arr: np.ndarray):
        """
        Center cropping implementation from ADM.
        https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
        用于得到ImageNet-512, ImageNet-256, ImageNet-64的专用做法
        @param image_size: 目标分辨率
        @param arr: 图像样本
        """
        pil_image = PIL.Image.fromarray(arr)
        while min(*pil_image.size) >= 2 * image_size:
            new_size = tuple(x // 2 for x in pil_image.size)
            assert len(new_size) == 2
            pil_image = pil_image.resize(new_size, resample=PIL.Image.Resampling.BOX)

        scale = image_size / min(*pil_image.size)
        new_size = tuple(round(x * scale) for x in pil_image.size)
        assert len(new_size) == 2
        pil_image = pil_image.resize(new_size, resample=PIL.Image.Resampling.BICUBIC)

        arr = np.array(pil_image)
        crop_y = (arr.shape[0] - image_size) // 2
        crop_x = (arr.shape[1] - image_size) // 2
        return arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size]

    if transform is None:
        return functools.partial(scale, output_width, output_height)
    if transform == 'center-crop':
        if output_width is None or output_height is None:
            raise click.ClickException('must specify --resolution=WxH when using ' + transform + 'transform')
        return functools.partial(center_crop, output_width, output_height)
    if transform == 'center-crop-wide':
        if output_width is None or output_height is None:
            raise click.ClickException('must specify --resolution=WxH when using ' + transform + ' transform')
        return functools.partial(center_crop_wide, output_width, output_height)
    if transform == 'center-crop-dhariwal':
        if output_width is None or output_height is None:
            raise click.ClickException('must specify --resolution=WxH when using ' + transform + ' transform')
        if output_width != output_height:
            raise click.ClickException(
                'width and height must match in --resolution=WxH when using ' + transform + ' transform')
        return functools.partial(center_crop_imagenet, output_width)
    assert False, 'unknown transform'


# ----------------------------------------------------------------------------

def open_dataset(source, *, max_images: Optional[int]):
    """
    打开某个数据集（仅支持文件夹与ZIP）
    @param source: 数据集路径（必须是一个文件夹/Zip文件）
    @param max_images: 需要的图像数量
    @return: 图像数量（若需要的图像数量大于数据集数量，这个就是数据集数量）和图像-类别迭代器
    """
    if os.path.isdir(source):
        return open_image_folder(source, max_images=max_images)
    elif os.path.isfile(source):
        if file_ext(source) == 'zip':
            return open_image_zip(source, max_images=max_images)
        else:
            raise click.ClickException(f'Only zip archives are supported: {source}')
    else:
        raise click.ClickException(f'Missing input file or directory: {source}')


# ----------------------------------------------------------------------------

def open_dest(dest: str) -> Tuple[str, Callable[[str, Union[bytes, str]], None], Callable[[], None]]:
    """
    获取此文件夹/文件的写入方法
    根据 dest（目标路径）决定输出是写到一个 zip 文件里还是写到一个文件夹里
    @param dest: 目标路径
    @return zip/文件夹:
    zip: 空字符, 方法, zip写入完成关闭器    方法：在dest指定的zip文件夹内创建fname文件，将data数据以二进制写入
    文件夹: 目标路径, 方法, 空    方法：在指定目标文件中，将data以二进制写入
    """
    dest_ext = file_ext(dest)

    if dest_ext == 'zip':
        if os.path.dirname(dest) != '':
            os.makedirs(os.path.dirname(dest), exist_ok=True)
        zf = zipfile.ZipFile(file=dest, mode='w', compression=zipfile.ZIP_STORED)

        def zip_write_bytes(fname: str, data: Union[bytes, str]):
            zf.writestr(fname, data)

        return '', zip_write_bytes, zf.close
    else:
        # If the output folder already exists, check that is empty.
        #
        # Note: creating the output directory is not strictly
        # necessary as folder_write_bytes() also mkdirs, but it's better
        # to give an error message earlier in case the dest folder
        # somehow cannot be created.
        if os.path.isdir(dest) and len(os.listdir(dest)) != 0:
            raise click.ClickException('--dest folder must be empty')
        os.makedirs(dest, exist_ok=True)

        def folder_write_bytes(fname: str, data: Union[bytes, str]):
            os.makedirs(os.path.dirname(fname), exist_ok=True)
            with open(fname, 'wb') as fout:
                if isinstance(data, str):
                    data = data.encode('utf8')
                fout.write(data)

        return dest, folder_write_bytes, lambda: None


# ----------------------------------------------------------------------------

@click.group()
def cmdline():
    """
    Dataset processing tool for dataset image data conversion and VAE encode/decode preprocessing.
    创建一个命令行工具的入口，并在程序执行任何实际任务之前，明确禁止在分布式设置中运行。如果有人试图在分布式环境
    （通过设置 WORLD_SIZE > 1）中启动这个数据集处理工具，它会立即报错并退出。
    """
    # os.environ获取所有环境变量，查看名为WORLD_SIZE的环境变量若不存在就是1说明是单机运行
    # 若存在就说明当前是分布式环境
    if os.environ.get('WORLD_SIZE', '1') != '1':
        raise click.ClickException('Distributed execution is not supported.')


# ----------------------------------------------------------------------------

# ************************执行转换，将数据集图像进行裁剪并整理为每10000个样本放在一个文件夹内*************************
@cmdline.command()
@click.option('--source', help='Input directory or archive name', metavar='PATH', type=str, required=True)  # 数据集所在路径
@click.option('--dest', help='Output directory or archive name', metavar='PATH', type=str, required=True)   # 处理完成后数据保存路径
@click.option('--max-images', help='Maximum number of images to output', metavar='INT', type=int)
@click.option('--transform', help='Input crop/resize mode', metavar='MODE',
              type=click.Choice(['center-crop', 'center-crop-wide', 'center-crop-dhariwal']))
@click.option('--resolution', help='Output resolution (e.g., 512x512)', metavar='WxH', type=parse_tuple)
def convert(
        source: str,
        dest: str,
        max_images: Optional[int],
        transform: Optional[str],
        resolution: Optional[Tuple[int, int]]
):
    """Convert an image dataset into archive format for training.
    把任意图像数据集 → 转换成「专用于训练扩散模型的标准归档格式」。

    Specifying the input images:

    \b
    --source path/                      Recursively load all images from path/
    --source dataset.zip                Load all images from dataset.zip

    Specifying the output format and path:

    \b
    --dest /path/to/dir                 Save output files under /path/to/dir
    --dest /path/to/dataset.zip         Save output files into /path/to/dataset.zip

    The output dataset format can be either an image folder or an uncompressed zip archive.
    Zip archives makes it easier to move datasets around file servers and clusters, and may
    offer better training performance on network file systems.

    Images within the dataset archive will be stored as uncompressed PNG.所有图片都存成无压缩的 PNG
    Uncompresed PNGs can be efficiently decoded in the training loop.

    Class labels are stored in a file called 'dataset.json' that is stored at the
    dataset root folder.  This file has the following structure:

    \b
    {
        "labels": [
            ["00000/img00000000.png",6],
            ["00000/img00000001.png",9],
            ... repeated for every image in the datase
            ["00049/img00049999.png",1]
        ]
    }

    If the 'dataset.json' file cannot be found, class labels are determined from
    top-level directory names.

    Image scale/crop and resolution requirements:

    Output images must be square-shaped and they must all have the same power-of-two
    dimensions.

    To scale arbitrary input image size to a specific width and height, use the
    --resolution option.  Output resolution will be either the original
    input resolution (if resolution was not specified) or the one specified with
    --resolution option.

    The --transform=center-crop-dhariwal selects a crop/rescale mode that is intended
    to exactly match with results obtained for ImageNet in common diffusion model literature:

    \b
    python dataset_tool.py convert --source=downloads/imagenet/ILSVRC/Data/CLS-LOC/train \\
        --dest=datasets/img64.zip --resolution=64x64 --transform=center-crop-dhariwal
    """
    PIL.Image.init()
    if dest == '':
        raise click.ClickException('--dest output filename or directory must not be an empty string')

    num_files, input_iter = open_dataset(source, max_images=max_images)     # 获得数据集迭代器
    archive_root_dir, save_bytes, close_dest = open_dest(dest)      # 获取用于保存处理完毕后样本的zip/文件夹的工具
    transform_image = make_transform(transform, *resolution if resolution is not None else (None, None))
    dataset_attrs = None

    labels = []
    for idx, image in tqdm(enumerate(input_iter), total=num_files):
        idx_str = f'{idx:08d}'
        archive_fname = f'{idx_str[:5]}/img{idx_str}.png'       # archive路径名 1/idx_str.png 前面这个1为每一万张图像换一个

        # Apply crop and resize.
        img = transform_image(image.img)
        if img is None:
            continue

        # Error check to require uniform image attributes across
        # the whole dataset.
        assert img.ndim == 3
        cur_image_attrs = {'width': img.shape[1], 'height': img.shape[0]}
        if dataset_attrs is None:
            dataset_attrs = cur_image_attrs
            width = dataset_attrs['width']
            height = dataset_attrs['height']
            if width != height:
                raise click.ClickException(
                    f'Image dimensions after scale and crop are required to be square.  Got {width}x{height}')
            if width != 2 ** int(np.floor(np.log2(width))):
                raise click.ClickException('Image width/height after scale and crop are required to be power-of-two')
        elif dataset_attrs != cur_image_attrs:
            err = [f'  dataset {k}/cur image {k}: {dataset_attrs[k]}/{cur_image_attrs[k]}' for k in
                   dataset_attrs.keys()]
            raise click.ClickException(
                f'Image {archive_fname} attributes must be equal across all images of the dataset.  Got:\n' + '\n'.join(
                    err))

        # Save the image as an uncompressed PNG.
        img = PIL.Image.fromarray(img)  # 获取数据的pil对象
        # 将图像编码为文件格式（PNG），但不是直接写入磁盘，而是写入内存缓冲区，同时使用format='png'已经将PIL对象转换为二进制放入缓存中
        # compress_level=0: 禁用 PNG 压缩。虽然文件会变大，但编码速度最快，这对于数据集预处理的批量操作非常重要。
        image_bits = io.BytesIO()
        img.save(image_bits, format='png', compress_level=0, optimize=False)
        # os.path.join(archive_root_dir, archive_fname)拼接路径获得图像文件的完整路径
        # image_bits.getbuffer(): 从内存缓冲区 image_bits 中获取包含 PNG 编码数据的字节内容
        # 因为是保存到文件夹内所以这里的save_bytes()用的是folder_write_bytes()方法
        save_bytes(os.path.join(archive_root_dir, archive_fname), image_bits.getbuffer())
        labels.append([archive_fname, image.label] if image.label is not None else None)     # 如果有类别信息就将类别信息和图像相对路径保存

    metadata = {'labels': labels if all(x is not None for x in labels) else None}
    save_bytes(os.path.join(archive_root_dir, 'dataset.json'), json.dumps(metadata))    # 将字典转换为json格式放在dest根路径之下
    close_dest()


# ----------------------------------------------------------------------------

# ******************************如有需要可以将整理完成的数据样本压缩进潜空间******************************
@cmdline.command()
@click.option('--model-url', help='VAE encoder model', metavar='URL', type=str, default='stabilityai/sd-vae-ft-mse',
              show_default=True)
@click.option('--source', help='Input directory or archive name', metavar='PATH', type=str, required=True)
@click.option('--dest', help='Output directory or archive name', metavar='PATH', type=str, required=True)
@click.option('--max-images', help='Maximum number of images to output', metavar='INT', type=int)
def encode(
        model_url: str,
        source: str,
        dest: str,
        max_images: Optional[int],
):
    """Encode pixel data to VAE latents."""
    PIL.Image.init()
    if dest == '':
        raise click.ClickException('--dest output filename or directory must not be an empty string')

    vae = StabilityVAEEncoder(vae_name=model_url, batch_size=1)
    num_files, input_iter = open_dataset(source, max_images=max_images)
    archive_root_dir, save_bytes, close_dest = open_dest(dest)
    labels = []

    for idx, image in tqdm(enumerate(input_iter), total=num_files):
        img_tensor = torch.tensor(image.img).to('cuda').permute(2, 0, 1).unsqueeze(0)
        mean_std = vae.encode_pixels(img_tensor)[0].cpu()
        idx_str = f'{idx:08d}'
        archive_fname = f'{idx_str[:5]}/img-mean-std-{idx_str}.npy'

        f = io.BytesIO()
        np.save(f, mean_std)
        save_bytes(os.path.join(archive_root_dir, archive_fname), f.getvalue())
        labels.append([archive_fname, image.label] if image.label is not None else None)

    metadata = {'labels': labels if all(x is not None for x in labels) else None}
    save_bytes(os.path.join(archive_root_dir, 'dataset.json'), json.dumps(metadata))
    close_dest()


# ----------------------------------------------------------------------------

# ********************用于将潜空间数据还原回像素空间，如有需要可以测试一下解码器的性能********************
@cmdline.command()
@click.option('--model-url', help='VAE encoder model', metavar='URL', type=str, default='stabilityai/sd-vae-ft-mse',
              show_default=True)
@click.option('--source', help='Input directory or archive name', metavar='PATH', type=str, required=True)
@click.option('--dest', help='Output directory or archive name', metavar='PATH', type=str, required=True)
@click.option('--max-images', help='Maximum number of images to output', metavar='INT', type=int)
def decode(
        model_url: str,
        source: str,
        dest: str,
        max_images: Optional[int],
):
    """Decode VAE latents to pixels."""
    PIL.Image.init()
    if dest == '':
        raise click.ClickException('--dest output filename or directory must not be an empty string')

    vae = StabilityVAEEncoder(vae_name=model_url, batch_size=1)
    num_files, input_iter = open_dataset(source, max_images=max_images)
    archive_root_dir, save_bytes, close_dest = open_dest(dest)
    labels = []

    for idx, image in tqdm(enumerate(input_iter), total=num_files):
        std_mean = image.img
        assert isinstance(std_mean, np.ndarray)
        lat = torch.tensor(std_mean).unsqueeze(0).cuda()
        pix = vae.decode(vae.encode_latents(lat))[0].permute(1, 2, 0).cpu().numpy()
        idx_str = f'{idx:08d}'
        archive_fname = f'{idx_str[:5]}/img{idx_str}.png'

        img = PIL.Image.fromarray(pix, 'RGB')
        image_bits = io.BytesIO()
        img.save(image_bits, format='png', compress_level=0, optimize=False)
        save_bytes(os.path.join(archive_root_dir, archive_fname), image_bits.getbuffer())
        labels.append([archive_fname, image.label] if image.label is not None else None)

    metadata = {'labels': labels if all(x is not None for x in labels) else None}
    save_bytes(os.path.join(archive_root_dir, 'dataset.json'), json.dumps(metadata))
    close_dest()


# ----------------------------------------------------------------------------

if __name__ == "__main__":
    cmdline()

# ----------------------------------------------------------------------------
