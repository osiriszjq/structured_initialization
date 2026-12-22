<h1 align="center">Structured Initialization for Vision Transformers</h1>

<p align="center">
  <a href="https://github.com/osiriszjq/">Jianqiao Zheng</a> ·
  <a href="https://lilac-lee.github.io/">Xueqian Li</a> ·
  <a href="https://scholar.google.com/citations?user=2pBBnegAAAAJ&amp;hl=en">Hemanth Saratchandran</a> ·
  <a href="https://www.adelaide.edu.au/directory/simon.lucey">Simon Lucey</a><br>
  Australian Institute for Machine Learning, The University of Adelaide
</p>

<p align="center">
  <a href="https://proceedings.neurips.cc/paper_files/paper/2025/hash/bfb18774dec57e4cbb45f230c0b6bc80-Abstract-Conference.html"><img src="https://img.shields.io/badge/NeurIPS-2025-68499E?style=flat" alt="NeurIPS 2025 proceedings"></a>
  <a href="https://arxiv.org/abs/2505.19985"><img src="https://img.shields.io/badge/arXiv-2505.19985-B31B1B?style=flat" alt="arXiv 2505.19985"></a>
  <a href="https://github.com/osiriszjq/structured_initialization/commit/7cd02f1a12d1d40a5cc4a589dff2bd46c62f5a2c"><img src="https://img.shields.io/badge/timm-Code%20diff-176EB0?style=flat" alt="View changes to timm"></a>
</p>

**Structured initialization gives a ViT a convolutional starting point.** Each head gets a target spatial offset, such as one patch to the right. We solve for query and key weights that approximate these impulse filters, then let attention adapt during training.

<p align="center">
  <a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/bfb18774dec57e4cbb45f230c0b6bc80-Paper-Conference.pdf#page=2"><img src="assets/structured-initialization.png" width="764" alt="Left, sampling query and key weights produces unstructured attention. Right, spatial impulse filters specify target attention maps used to solve for the weights."></a>
</p>

## Implementation

[`vision_transformer.py`](pytorch-image-models-1.0.22/timm/models/vision_transformer.py) · [Original code diff](https://github.com/osiriszjq/structured_initialization/commit/7cd02f1a12d1d40a5cc4a589dff2bd46c62f5a2c) · [Upstream `timm`](http://github.com/rwightman/pytorch-image-models)

We tested the official implementation with `timm` 1.0.22. The bundled code retains its [Apache-2.0 license](pytorch-image-models-1.0.22/LICENSE).

The [2024 preprint repository](https://github.com/osiriszjq/impulse_init) includes a [Colab notebook](https://colab.research.google.com/github/osiriszjq/impulse_init/blob/main/Impulse_Initialization.ipynb) illustrating the idea behind impulse initialization.

## Training

Run from [`pytorch-image-models-1.0.22/`](pytorch-image-models-1.0.22/). Replace `[initialization/method]` with `impulse`, `default`, or `mimetic`. Join the lines in each command with spaces before running it.

<details>
<summary><strong>ImageNet-1K</strong> · ViT-Base/16 · 16 GPUs</summary>

Replace `[/path/to/your/ImageNet-1k]` with the ImageNet-1K dataset root.

```
torchrun --nproc_per_node=16 train.py [/path/to/your/ImageNet-1k]
    --train-split train 
    --val-split val
    --input-size 3 224 224
    --mean 0.485 0.456 0.406
    --std 0.229 0.224 0.225
    --num-classes 1000
    --seed 42
    --model vit_base_patch16_224
    --model-kwargs img_size=224 weight_init=skip post_weight_init=[initialization/method]
    -j 10 
    -b 64
    --lr-base-size 512
    --lr-base 5e-4
    --lr-base-scale linear
    --warmup-lr 1e-6
    --min-lr 1e-5
    --weight-decay 0.05
    --opt adamw
    --opt-eps 1e-8
    --epochs 300
    --sched cosine
    --warmup-epochs 5
    --cooldown-epochs 10
    --amp
    --aa rand-m9-mstd0.5-inc1
    --cutmix 1.0
    --mixup 0.8
    --reprob 0.25
    --smoothing 0.1
    --drop 0.0
    --color-jitter 0.3
    --drop-path 0.1
    --crop-pct 0.875
    --aug-repeats 3.0
    --pin-mem
```

</details>

<details>
<summary><strong>Small Datasets</strong> · ViT-Tiny/16 · 8 GPUs</summary>

Set `[/path/to/your/data/folder]`, `[dataset/name]`, and `[num/classes]`. For CIFAR-10, use `--dataset torch/CIFAR10` and `--num-classes 10`.

```
torchrun --nproc_per_node=8 train.py [/path/to/your/data/folder]
    --dataset torch/[dataset/name]
    --dataset-download
    --input-size 3 224 224
    --mean 0.485 0.456 0.406
    --std 0.229 0.224 0.225
    --seed 0
    --num-classes [num/classes]
    --model vit_tiny_patch16_224
    --model-kwargs img_size=224 post_weight_init=[initialization/method]
    --model-ema-decay 0.9999 
    -j 10
    -b 64
    --lr 2e-3
    --layer-decay 1.0
    --warmup-lr 1e-6
    --min-lr 1e-6
    --weight-decay 0.05
    --opt adamw
    --opt-eps 1e-8
    --epochs 300
    --sched cosine
    --warmup-epochs 50
    --amp
    --aa rand-m9-mstd0.5-inc1
    --cutmix 1.0
    --mixup 0.8
    --reprob 0.25
    --smoothing 0.1
    --drop 0.0
    --color-jitter 0.4
    --drop-path 0.1
    --crop-pct 0.875
    --pin-mem
```

</details>

## Citation

```
@inproceedings{NEURIPS2025_bfb18774,
 author = {Zheng, Jianqiao and Li, Xueqian and Saratchandran, Hemanth and Lucey, Simon},
 booktitle = {Advances in Neural Information Processing Systems},
 doi = {10.52202/085713-4413},
 editor = {D. Belgrave and C. Zhang and H. Lin and R. Pascanu and P. Koniusz and M. Ghassemi and N. Chen},
 pages = {132486--132511},
 publisher = {Curran Associates, Inc.},
 title = {Structured Initialization for Vision Transformers},
 url = {https://proceedings.neurips.cc/paper_files/paper/2025/file/bfb18774dec57e4cbb45f230c0b6bc80-Paper-Conference.pdf},
 volume = {38, Main Conference},
 year = {2025}
}
```
