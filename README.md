# Tiny GhostNet for Fruit Classification

A 10-class fruit classifier with **9,626 parameters** (limit: 10,000), using 64×64 input images.

## Architecture

GhostNet makes half of each layer's channels with a 1×1 convolution and the other half with a cheap depthwise 3×3. The savings buy more channels and blocks than a ResNet of the same size.

| Layer | Output (channels × size) | Parameters |
|---|---|---|
| Input | 3 × 64 × 64 | |
| Stem (3×3 conv, stride 2) | 14 × 32 × 32 | 406 |
| Ghost bottleneck (stride 2) | 16 × 16 × 16 | 1,274 |
| Ghost bottleneck (residual) | 16 × 16 × 16 | 1,274 |
| Ghost bottleneck (stride 2) | 28 × 8 × 8 | 2,236 |
| Ghost bottleneck (residual) | 28 × 8 × 8 | 2,666 |
| 1×1 conv | 44 × 8 × 8 | 1,320 |
| Head (average pool, dropout, linear) | 10 | 450 |
| **Total** | | **9,626** |

## Training

- AdamW with a short warmup and cosine learning rate decay
- Strong data augmentation on the GPU
- Exponential moving average (EMA) of the weights, which is what gets saved
- Optional knowledge distillation from a pretrained teacher (off by default, `DISTILL = False`)

All settings are at the top of `challenge_train.py`.

## Augmentation: ours vs. PyTorch's

By default (`AUG_MODE = "gpu_strong"`) we use our own `gpu_augment()` instead of the usual torchvision transforms. It augments a whole batch at once on the GPU, while torchvision pipelines in a `DataLoader` typically work one image at a time on the CPU.

The table compares it with our torchvision pipeline (`AUG_MODE = "torchvision_strong"`):

| | `gpu_augment()` | torchvision pipeline |
|---|---|---|
| Geometry | Zoom, stretch, rotation, flip and shift in one step | Flip, rotation and crop one after another |
| Zoom | In and out | Mostly in (random crop) |
| Rotation | Up to ±30°, on 70% of images | Up to ±15° |
| Brightness, contrast, saturation | ±40% | ±30% |
| Hue | Larger shift, on 50% of images (fast RGB approximation) | Very small shift |
| Grayscale, blur, noise | Yes | No |
| Random erasing | 50% of images | 50% of images |

Random values are drawn separately for each image, except the blur strength, which is shared by the batch.

## Usage

Install the packages in `requirements.txt`, then:

```bash
python challenge_train.py   # trains and saves model.torch
python challenge_test.py    # evaluates it and writes result_<date>.txt
```
