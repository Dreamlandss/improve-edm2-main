# Anonymous Implementation

This repository contains the implementation accompanying our ICLR 2027 submission. The code is based on the official EDM2 implementation released by NVIDIA. The original copyright notices and license information are retained in the source files.

The following example shows how to train and evaluate **Configuration E on CIFAR-10**.

## Training

To train Configuration E on CIFAR-10 using 4 GPUs:

```bash
torchrun --standalone --nproc_per_node=4 train_edm2.py \
    --outdir=training-runs/edm2-cifar10 \
    --data=datasets/cifar-10.zip \
    --preset=edm2-cifar10 \
    --batch-gpu=128 \
    --snapshot=5Mi \
    --checkpoint=50Mi \
    --augment=0.12
```

To run Configuration F, make the following two modifications:

1. In `training_loop.py`, disable **uncertainty-based multi-task training** at lines 141 and 168.
2. In `networks_edm2.py`, modify the **MP-Cat and MP-Sum** operations at lines 94 and 110.

Other experimental configurations and implementation details are provided in the comments of the source code.

## EMA Reconstruction

For each checkpoint, the post-hoc EMA length can be reconstructed using:

```bash
python reconstruct_phema.py \
    --indir=training-runs/edm2-cifar10 \
    --outdir=out/edm2-cifar10 \
    --outstd=0.010,0.015,...,0.200 \
    --batch=8 \
    --outkimg=0062914
```

The `--outstd` option specifies the EMA length sweep used in our evaluation.

## FID Evaluation

FID can be evaluated using a reconstructed EMA checkpoint:

```bash
torchrun --standalone --nproc_per_node=4 calculate_metrics.py gen \
    --net=out/edm2-cifar10/phema-0062914-0.080.pkl \
    --ref=fid-refs/cifar10-32-edm2-inception-dino.pkl \
    --seed=123456789 \
    --steps=18
```

The same evaluation procedure is used for the reported FID results in the paper.


## License

This implementation is based on the official EDM2 implementation released by NVIDIA. The original copyright notices and license information are retained. Please refer to `LICENSE` for the applicable license terms.
