# TDM Optoelectronic Neural Networks for 16-Class EMNIST

Code accompanying the article:

> **Optoelectronic hybrid computing from handwritten digits to binary based on time-division multiplexed neural networks**
> Licheng Guo
> *Optics and Lasers in Engineering*, vol. 208, article 110178 (2027)
> DOI: [10.1016/j.optlaseng.2026.110178](https://doi.org/10.1016/j.optlaseng.2026.110178)

[中文说明](README.zh-CN.md)

## Overview

This repository compares one optoelectronic architecture with purely optical and
electronic baselines under an identical bit-level interface, so that the contribution
of the optical front end can be isolated from the contribution of the classifier
behind it.

A handwritten hexadecimal digit (`0`-`9`, `A`-`F`) is expanded into bit
channels. In the optoelectronic variants each channel is multiplied by a learnable
binary amplitude mask, propagated in free space, multiplied by a learnable phase
profile and detected. Because the decision is taken **bit by bit**, a systematic
error-correcting code - Hamming(7,4) - can be applied *after* detection: the three
parity bits let a single erroneous bit be located and flipped.

## Repository layout

```
.
├── dataset/EMNIST/{0..9,A..F}/      # 72,000 PNGs, 4,500 per class
├── TDM-DOENN/                       # optoelectronic, one phase layer, 4-bit raw coding
├── TDM-DOENN_with_Hamming_Check_Mechanism/   # same optics, Hamming(7,4)
├── TDM-DNN_with_Hamming_Check_Mechanism/     # purely optical, three phase layers
├── TDM-MLP_with_Hamming_Check_Mechanism/     # electronic baseline, one hidden layer
├── TDM-CNN_with_Hamming_Check_Mechanism/     # electronic baseline, four conv blocks
├── scripts/verify_dataset.py        # integrity check of the committed data
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

Every variant directory is self-contained and follows the same layout:

```
<variant>/
├── main.py                                    # hyper-parameters, two-stage schedule
├── train.py                                   # dataset, bit encoding, train/eval loops
├── model/<Model>.py                           # network definition
├── model_pth/bestmodel.pth                    # saved weights (state_dict)
├── visualizations/                            # figure scripts and rendered PNGs
└── classification_performance_statistics/     # bit-level accuracy / error distribution
```

## Variants

| Directory | Kind | Coding | Input | Epochs | Learning rate (cosine, start → end) | Batch (train / test) |
| --- | --- | --- | --- | --- | --- | --- |
| `TDM-DOENN` | optoelectronic, 1 phase layer | 4-bit raw | 200x200 | 10 + 20 | 0.01 → 1e-4, then 0.005 → 5e-5 | 256 / 400 |
| `TDM-DOENN_with_Hamming` | optoelectronic, 1 phase layer | Hamming(7,4) | 200x200 | 10 + 20 | 0.01 → 1e-4, then 0.005 → 5e-5 | 256 / 700 |
| `TDM-DNN_with_Hamming` | purely optical, 3 phase layers | Hamming(7,4) | 200x200 | 30 | 0.01 → 1e-4 | 128 / 700 |
| `TDM-MLP_with_Hamming` | electronic MLP | Hamming(7,4) | 100x100 | 30 | 0.01 → 5e-5 | 256 / 700 |
| `TDM-CNN_with_Hamming` | electronic CNN | Hamming(7,4) | 200x200 | 30 | 0.005 → 1e-5 | 256 / 700 |

The two TDM-DOENN variants are trained in two stages and anneal once per stage:
the first range applies to the mask/phase stage, the second to the fully connected
stage. Every other variant anneals once over its 30 epochs.

## Optical model

The optical variants share the same angular-spectrum propagator: the field is
transformed to the spatial-frequency domain, multiplied by the free-space transfer
function and transformed back.

```
u_out = IFFT( FFT(u_in) * exp(j k z sqrt(1 - (lambda fx)^2 - (lambda fy)^2)) )
```

with k = 2*pi/lambda. The physical constants used everywhere in this repository are:

| Symbol | Value | Meaning |
| --- | --- | --- |
| N | 200 (100 for the MLP) | grid size |
| pixel_size | 8e-6 m | pixel pitch |
| distance | 1e-2 m | propagation distance between planes |
| wavelength | 656e-9 m | illumination wavelength |
| num_bits | 4 or 7 | bit channels per symbol |

The amplitude masks are parametrised by random logits, pushed through a sigmoid and
compared against 0.5; gradients are passed by the straight-through estimator
`binary.detach() - prob.detach() + prob`.

There are two optical topologies:

* **TDM-DOENN** - one diffractive phase layer. Training is split into two stages:
  the first 10 epochs learn masks and phase jointly, and the detected intensity is
  average-pooled by 4 with sigmoid activation and classified by one fully connected
  layer. The second 20 epochs graft on a larger fully connected layer, freeze masks
  and phase, and train only that layer.
* **TDM-DNN** - three cascaded phase layers, no fully connected layer. Two detector
  windows of the focal plane are summed into two intensity values that are used
  directly as logits. The loss adds an energy-efficiency term (energy landing in the
  correct detector relative to total energy) and a total-variation smoothness term on
  the phase profiles.

The electronic baselines keep exactly the same bit interface and the same learnable
masks, but replace the optical propagation with a small MLP (12 hidden units) or a
four-block CNN.

## Dataset

`dataset/EMNIST` holds a frozen 16-class snapshot: 4,500 PNG images per class,
28x28 pixels, 72,000 images in total (about 29 MB). It is committed so that the
reported numbers can be reproduced without any download. Details, provenance and the
caveats around the split are documented in [dataset/README.md](dataset/README.md).

Verify the checkout at any time:

```bash
python scripts/verify_dataset.py
```

The training code locates the data as `../dataset/EMNIST` relative to each variant
directory, so keep the repository layout unchanged.

## Quick start

```bash
# 1. environment (CUDA 12.8 wheels shown; a CPU-only install also works, but slower)
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128

# 2. confirm the data snapshot
python scripts/verify_dataset.py

# 3. train one variant (writes <variant>/model_pth/bestmodel.pth)
cd TDM-DOENN
python main.py
```

To reproduce the statistics and figures of a trained variant, run its scripts from the
repository root - they resolve their own paths, and they load
`model_pth/bestmodel.pth`, so a variant must be trained first:

```bash
python TDM-DOENN/classification_performance_statistics/bit-level_accuracies_and_error_distribution_pattern.py
python TDM-DOENN/visualizations/masks_visualization.py
python TDM-DOENN/visualizations/phase_distribution_visualization.py
```

The same three commands exist for every variant, with the file names
`phase_distributions_visualization.py` (plural) in `TDM-DNN_with_Hamming_Check_Mechanism`
and no `phase_*` script in the CNN and MLP baselines, which have no phase profile.

## Reported results

All figures below are reproduced from the associated article. The test split is the
20% stratified hold-out of the 72,000 images, i.e. 14,400 hexadecimal symbols.

Exact-symbol accuracy - a symbol counts as correct only when all of its bits are
correct (for the Hamming variants, after correction):

| Variant | Before correction | After correction |
| --- | --- | --- |
| TDM-DOENN (4-bit raw) | 84.29% | - |
| TDM-DOENN + Hamming(7,4) | 84.66% | 91.97% |
| TDM-DNN + Hamming(7,4) | 54.82% | 70.60% |
| TDM-MLP + Hamming(7,4) | 76.57% | 86.10% |
| TDM-CNN + Hamming(7,4) | 90.15% | 95.58% |

Per-bit accuracy:

| Variant | Bit 3 | Bit 2 | Bit 1 | Bit 0 |
| --- | --- | --- | --- | --- |
| TDM-DOENN (4-bit raw) | 95.19% | 94.67% | 94.64% | 94.67% |
| TDM-DOENN + Hamming, before | 95.23% | 94.72% | 94.65% | 95.04% |
| TDM-DOENN + Hamming, after | 95.84% | 95.81% | 96.15% | 95.99% |
| TDM-DNN + Hamming, before | 86.59% | 83.52% | 86.75% | 78.85% |
| TDM-DNN + Hamming, after | 86.46% | 84.14% | 87.66% | 83.51% |
| TDM-MLP + Hamming, before | 91.85% | 91.65% | 92.06% | 91.70% |
| TDM-MLP + Hamming, after | 93.19% | 92.83% | 93.22% | 92.65% |
| TDM-CNN + Hamming, before | 96.69% | 96.26% | 97.47% | 96.93% |
| TDM-CNN + Hamming, after | 97.66% | 97.49% | 98.15% | 97.68% |

Per-symbol error profiles (how many of the 14,400 test symbols had 0, 1, 2, 3 or 4
wrong bits, before and after correction) are reported in the article. Hamming(7,4)
raises the share of completely correct symbols by turning most one-bit failures into
successes.

## Citation

If you use this code, please cite the article; the metadata is in
[CITATION.cff](CITATION.cff).

```
Guo, L. (2027). Optoelectronic hybrid computing from handwritten digits to binary
based on time-division multiplexed neural networks. Optics and Lasers in Engineering,
208, 110178. https://doi.org/10.1016/j.optlaseng.2026.110178
```

## License

Source code is released under the [MIT License](LICENSE). The handwritten character
images are derived from EMNIST / NIST SD 19 and carry their own upstream terms; see
[dataset/README.md](dataset/README.md).
