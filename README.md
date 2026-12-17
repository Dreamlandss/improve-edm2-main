# Implementation

This repository contains the implementation accompanying our work on improving the training dynamics of EDM2. The code is based on the official EDM2 implementation released by NVIDIA. The original copyright notices and license information are retained in the source files.

We provide training and evaluation scripts for CIFAR-10, AFHQv2-64, and FFHQ-64. The following sections describe how to train the models, reconstruct post-hoc exponential moving averages (PHEMA), and evaluate generation quality using FID.

## Training

The following examples show how to train the models on the three datasets using 4 GPUs.

**CIFAR-10**

```bash
torchrun --standalone --nproc_per_node=4 train_edm2.py \
    --outdir=training-runs/edm2-cifar10 \
    --data=datasets/cifar-10.zip \
    --preset=edm2-cifar10 \
    --batch-gpu=128 \
    --snapshot=2Mi \
    --checkpoint=50Mi \
    --augment=0.12
```

**AFHQv2-64**

```bash
torchrun --standalone --nproc_per_node=4 train_edm2.py \
    --outdir=training-runs/edm2-afhqv2 \
    --data=datasets/afhqv2-64.zip \
    --preset=edm2-afhqv2 \
    --batch-gpu=64 \
    --snapshot=2Mi \
    --checkpoint=50Mi \
    --augment=0.15
```

**FFHQ-64**

```bash
torchrun --standalone --nproc_per_node=4 train_edm2.py \
    --outdir=training-runs/edm2-ffhq \
    --data=datasets/ffhq-64.zip \
    --preset=edm2-ffhq \
    --batch-gpu=64 \
    --snapshot=2Mi \
    --checkpoint=50Mi \
    --augment=0.15
```

To train Configuration F, make the following two modifications:

1. In `training_loop.py`, disable **uncertainty-based multi-task training** at lines 141 and 168.
2. In `networks_edm2.py`, modify the **MP-Sum** operations at lines 110.

Other experimental configurations and implementation details are provided in the comments of the source code.

## Pretrained Models and Training Snapshots

To facilitate future community research, we provide the network snapshots of Configurations E and F throughout the 0–200M training process on Hugging Face:

**[Hugging Face: improve-edm2](https://huggingface.co/Dreamland1235/improve-edm2)**

These snapshots allow users to reconstruct post-hoc exponential moving average (PHEMA) models at different training stages with different EMA lengths. This enables further investigation of the temporal evolution of generation quality, training dynamics, and the effects of EMA length throughout training.

Please note that Configuration F is not available for FFHQ-64. The released FFHQ-64 snapshots correspond to Configuration E.

We also provide selected pretrained models corresponding to the best FID achieved in our experiments:

| Dataset | Configuration | Pretrained model                                                                                                                |
|---|--------------|---------------------------------------------------------------------------------------------------------------------------------|
| CIFAR-10 | F            | [phema-0104857-0.110.pkl](https://huggingface.co/Dreamland1235/improve-edm2/resolve/main/CIFAR10/F/out/phema-0104857-0.110.pkl) |
| AFHQv2-64 | E            | [phema-0062914-0.010.pkl](https://huggingface.co/Dreamland1235/improve-edm2/resolve/main/AFHQV2/E/out/phema-0062914-0.010.pkl)  |
| FFHQ-64 | E            | [phema-0094371-0.015.pkl](https://huggingface.co/Dreamland1235/improve-edm2/resolve/main/FFHQ/E/out/phema-0094371-0.015.pkl)    |

## EMA Reconstruction

For each training checkpoint, the post-hoc EMA length can be reconstructed using:

```bash
python reconstruct_phema.py \
    --indir=training-runs/edm2-cifar10 \
    --outdir=out/edm2-cifar10 \
    --outstd=0.010,0.015,...,0.200 \
    --batch=8 \
    --outkimg=0058720
```

The `--outstd` option specifies the EMA length sweep used in our evaluation. The released Hugging Face checkpoints can also be used as starting points for further EMA reconstruction experiments.

## FID Evaluation

FID can be evaluated using the selected pretrained models or reconstructed EMA checkpoints.

For example, to evaluate the CIFAR-10 Configuration F model using one GPU:

```bash
torchrun --standalone --nproc_per_node=1 calculate_metrics.py gen \
    --net=https://huggingface.co/Dreamland1235/improve-edm2/resolve/main/CIFAR10/F/out/phema-0104857-0.110.pkl \
    --ref=fid-refs/cifar10-32-edm2-inception-dino.pkl \
    --seed=123456789 \
    --steps=18
```

To evaluate the other datasets, replace `--net` and `--ref` with the corresponding pretrained model and reference statistics:

- **AFHQv2-64:** use the [Configuration E checkpoint](https://huggingface.co/Dreamland1235/improve-edm2/resolve/main/AFHQV2/E/out/phema-0062914-0.010.pkl) and `fid-refs/afhqv2-64-edm2-inception-dino.pkl`.
- **FFHQ-64:** use the [Configuration E checkpoint](https://huggingface.co/Dreamland1235/improve-edm2/resolve/main/FFHQ/E/out/phema-0104857-0.015.pkl) and `fid-refs/ffhq-64-edm2-inception-dino.pkl`.

The same evaluation procedure is used for the reported FID results in the paper.

## License

This implementation is based on the official EDM2 implementation released by NVIDIA. The original copyright notices and license information are retained. Please refer to `LICENSE` for the applicable license terms.