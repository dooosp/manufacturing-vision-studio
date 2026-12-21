# Paired inspection benchmark on MVTec AD

**32 of 353 test images received an automatic decision from v2.** It deferred 321 images, including 244 of 269 defects. This is a poor fit for automatic screening under the single-reference protocol. The v2 image AUROCs below describe small subsets. They cannot establish a gain across the test population.

[Aggregate JSON](real-dataset-benchmark.json) · [Evaluation code](../../../src/manufacturing_vision_studio/mvtec_eval.py) · [Data policy](../../../THIRD_PARTY_DATA.md)

## Coverage comes first

The three categories contain 804 normal training images, 84 normal test images and 269 defective test images. The scan used all test samples. Each category had a fixed train/good reference and 20 separate calibration candidates. Columns G and D count normal and defective images. A score requires successful alignment. An automatic decision also requires a calibration threshold.

| Category | Model | Train | N | Calibrated | Scored G | Scored D | Abstain G | Abstain D | Errors | Auto | Scored % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metal_nut | v1 | 220 | 115 | 20 | 22 | 93 | 0 | 0 | 0 | 115 | 100.00% |
| metal_nut | v2 | 220 | 115 | 4 | 3 | 11 | 19 | 82 | 0 | 14 | 12.17% |
| screw | v1 | 320 | 160 | 20 | 41 | 119 | 0 | 0 | 0 | 160 | 100.00% |
| screw | v2 | 320 | 160 | 4 | 4 | 14 | 37 | 105 | 0 | 18 | 11.25% |
| grid | v1 | 264 | 78 | 20 | 21 | 57 | 0 | 0 | 0 | 78 | 100.00% |
| grid | v2 | 264 | 78 | 0 | 0 | 1 | 21 | 56 | 0 | 0 | 1.28% |

The 320 alignment abstentions include 243 defects. On grid, the one scored image is defective. Its score contributes to pixel metrics, but calibration yielded zero usable normals. It also goes to review. Single-class image AUROC and FPR at 95% TPR are undefined.

## All scored images

| Category | Model | Scored | Image AUROC | Pixel AUROC | Pixel F1 | Image FPR95 | Valid pixels % | Excluded defect pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metal_nut | v1 | 115 | 0.3143 | 0.7469 | 0.3168 | 1.0000 | 99.48% | 0 |
| metal_nut | v2 | 14 | 0.8788 | 0.7987 | 0.1418 | 1.0000 | 92.02% | 0 |
| screw | v1 | 160 | 0.3913 | 0.7750 | 0.0138 | 0.9268 | 99.15% | 0 |
| screw | v2 | 18 | 0.9107 | 0.9321 | 0.0911 | 0.2500 | 85.66% | 0 |
| grid | v1 | 78 | 0.6433 | 0.5595 | 0.0160 | 0.9048 | 98.22% | 2529 |
| grid | v2 | 1 | N/A | 0.7900 | 0.3738 | N/A | 93.93% | 0 |

## Same images and shared pixel support

| Category | Model | Scored | Image AUROC | Pixel AUROC | Pixel F1 | Image FPR95 | Valid pixels % | Excluded defect pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metal_nut | v1 | 14 | 0.3636 | 0.7450 | 0.0990 | 1.0000 | 92.01% | 0 |
| metal_nut | v2 | 14 | 0.8788 | 0.7987 | 0.1418 | 1.0000 | 92.01% | 0 |
| screw | v1 | 18 | 0.4821 | 0.8154 | 0.0216 | 1.0000 | 85.47% | 0 |
| screw | v2 | 18 | 0.9107 | 0.9320 | 0.0911 | 0.2500 | 85.47% | 0 |
| grid | v1 | 1 | N/A | 0.4969 | 0.0246 | N/A | 93.06% | 0 |
| grid | v2 | 1 | N/A | 0.7898 | 0.3738 | N/A | 93.06% | 0 |

Pixel metrics exclude out-of-frame pixels and all unscored images. The shared comparison uses the intersection of valid pixels and each model's own image score. For metal nuts only 3 good and 11 defective images are paired. Screws have 4 good and 14 defective pairs. A high AUROC on those images can coexist with many misses at a fixed threshold.

## Operating costs

Each false alarm costs one unit. Misses cost 10 or 100 units. Thresholds are the 95th and 90th percentiles of successful calibration scores respectively. A score strictly above the threshold triggers an alert. Cost per request is (false alarms + weight × misses) divided by all requests. Review time and the outcomes of manual decisions are unknown. Full deferral therefore has zero automatic cost. This prevents ranking total operating cost from this table alone.

| Category | Model | FN weight | Threshold | FN | FP | Cost per request | Review | Review % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metal_nut | v1 | 10 | 228.1244 | 93 | 2 | 8.1043 | 0 | 0.00% |
| metal_nut | v1 | 100 | 222.4617 | 93 | 2 | 80.8870 | 0 | 0.00% |
| metal_nut | v2 | 10 | 66.3827 | 2 | 1 | 0.1826 | 101 | 87.83% |
| metal_nut | v2 | 100 | 66.3337 | 2 | 1 | 1.7478 | 101 | 87.83% |
| screw | v1 | 10 | 159.7809 | 109 | 10 | 6.8750 | 0 | 0.00% |
| screw | v1 | 100 | 158.4824 | 93 | 16 | 58.2250 | 0 | 0.00% |
| screw | v2 | 10 | 65.8307 | 12 | 0 | 0.7500 | 142 | 88.75% |
| screw | v2 | 100 | 62.8468 | 11 | 0 | 6.8750 | 142 | 88.75% |
| grid | v1 | 10 | 156.7167 | 55 | 0 | 7.0513 | 0 | 0.00% |
| grid | v1 | 100 | 150.0362 | 50 | 1 | 64.1154 | 0 | 0.00% |
| grid | v2 | 10 | N/A | 0 | 0 | 0.0000 | 78 | 100.00% |
| grid | v2 | 100 | N/A | 0 | 0 | 0.0000 | 78 | 100.00% |
| All | v1 | 10 | by category | 257 | 12 | 7.3144 | 0 | 0.00% |
| All | v1 | 100 | by category | 236 | 19 | 66.9093 | 0 | 0.00% |
| All | v2 | 10 | by category | 14 | 1 | 0.3994 | 321 | 90.93% |
| All | v2 | 100 | by category | 13 | 1 | 3.6856 | 321 | 90.93% |

## Failure analysis

At 10×, v1 missed all 93 defective nuts, including 23 scratches. Two good nuts exceeded the alert threshold. v2 missed two scratches and flagged one good nut. On screws v2 missed 4 manipulated fronts, 2 head scratches, 3 neck scratches, 2 side-thread defects and 1 top-thread defect. Reducing the threshold for the 100× scenario recovered one screw defect. Four usable calibration scores in each of these categories give unstable tails.

The alignment checks recorded the following reasons. No rejected image was counted as normal.

| Category | Alignment rejection | Count |
| --- | --- | --- |
| metal_nut | Low post-registration correlation | 82 |
| metal_nut | Affine distortion exceeds similarity model | 12 |
| metal_nut | Rotation or scale is out of range | 7 |
| screw | Affine distortion exceeds similarity model | 131 |
| screw | No stable geometric alignment | 11 |
| grid | No stable geometric alignment | 50 |
| grid | Low post-registration correlation | 13 |
| grid | Affine distortion exceeds similarity model | 14 |

One hypothesis is that the single reference cannot represent distinct poses, specular appearances and repeating patterns. Rejection codes identify where registration failed. They do not identify the physical cause. A follow-up experiment could compare reference selection strategies on separate validation images before a new held-out test.

## Prediction time in milliseconds

| Category | Model | Mean | Median | p95 |
| --- | --- | --- | --- | --- |
| metal_nut | v1 | 30.68 | 30.65 | 31.67 |
| metal_nut | v2 | 241.11 | 271.41 | 310.74 |
| screw | v1 | 62.06 | 61.76 | 64.59 |
| screw | v2 | 288.45 | 297.95 | 357.94 |
| grid | v1 | 62.79 | 62.43 | 66.35 |
| grid | v2 | 124.83 | 60.91 | 324.17 |

Apple M4 Pro, arm64, Python 3.12.13, OpenCV 4.14.0, NumPy 2.4.6. One OpenCV thread. Calibration preceded testing. The timer includes rejected predictions and excludes file I/O, decoding, ground-truth scoring and report generation.

## Protocol and reproduction

Code revision `e4810fc09e4d659fe0655a7cee09eec7447c5b16`. In each category, order train/good by file SHA-256, deduplicate exact pixel matches, take the first reference and the next 20 for calibration. No test labels set thresholds. The models use native resolution. v1 scores the maximum channel difference after translation. v2 scores normalized grayscale and gradient residuals. Image scores average the highest 0.1% of valid residuals. Model masks define pixel F1. Pixel ROC uses residual bins of 1/128. Tied scores count half credit. The JSON separates pooled scores from the mean across categories. A macro metric is undefined when any required category is undefined.

Use an external dataset and a new external output path. Supply the acknowledgement only after reviewing and accepting the terms.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
uv run --frozen mvs-mvtec eval "$DATA" --categories metal_nut screw grid \
  --acknowledge-noncommercial-license --output "$OUT/real-dataset-benchmark.json"
```

The recorded JSON SHA-256 is `30477ed3a8571997f54e8503128751152f4fc5ff051c3f0f11e6d532c2c9ddf6`. Elapsed times vary. The second run checked dataset hashes, pairwise image rankings, FPR95, pixel confusion counts, misses, false alarms, deferrals and costs.

## Separate synthetic perturbation tests

These use the project plate at seeds 7, 19 and 41. The table shows maximum background pixel FPR, minimum scratch recall, maximum absolute pose errors and minimum valid area. Review rows have no mask. No positive scratch pixels fell outside support. Run `uv run pytest -s tests/test_perturbation_robustness.py` to print the per-seed values.

| Condition | Model | FPR | Recall | Angle ° | X px | Y px | Overlap | Review reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bright | v1 | 45.17415% | — | 0.0000 | 0.0000 | 0.0000 | 100.00% | — |
| bright | v2 | 0.00000% | — | 0.0027 | 0.0266 | 0.0368 | 96.39% | — |
| dark | v1 | 87.77974% | — | 0.0000 | 0.0000 | 0.0000 | 100.00% | — |
| dark | v2 | 0.00000% | — | 0.0003 | 0.0044 | 0.0068 | 96.64% | — |
| rotate1.5 | v1 | 6.75027% | — | 1.5000 | 0.0000 | 1.0000 | 99.74% | — |
| rotate1.5 | v2 | 0.00000% | — | 0.0001 | 0.0006 | 0.0004 | 95.73% | — |
| rotate5 | v1 | 16.01730% | — | 5.0000 | 1.0000 | 8.0000 | 97.73% | — |
| rotate5 | v2 | 0.00000% | — | 0.0012 | 0.0004 | 0.0005 | 92.89% | — |
| move15 | v1 | 5.00000% | — | 0.0000 | 3.0000 | 0.0000 | 97.66% | — |
| move15 | v2 | 0.00000% | — | 0.0013 | 0.0046 | 0.0017 | 94.40% | — |
| move25 | v1 | 21.16022% | — | 0.0000 | 13.0000 | 6.0000 | 94.60% | — |
| move25 | v2 | 0.00000% | — | 0.0019 | 0.0046 | 0.0051 | 88.07% | — |
| noise | v1 | 2.08435% | — | 0.0000 | 0.0000 | 0.0000 | 100.00% | — |
| noise | v2 | 0.00000% | — | 0.0026 | 0.0041 | 0.0066 | 96.58% | — |
| scratch | v1 | 0.00000% | 0.00% | 0.0000 | 0.0000 | 0.0000 | 100.00% | — |
| scratch | v2 | 0.00000% | 98.81% | 0.0000 | 0.0001 | 0.0003 | 97.28% | — |
| thin_scratch | v1 | 0.00000% | 0.00% | 0.0000 | 0.0000 | 0.0000 | 100.00% | — |
| thin_scratch | v2 | 0.00000% | 98.21% | 0.0001 | 0.0002 | 0.0007 | 97.28% | — |
| different | v1 | 98.91046% | — | 0.0000 | 12.0000 | 12.0000 | 94.60% | — |
| different | v2 | — | — | — | — | — | — | Low post-registration correlation, No stable geometric alignment |
| blur60 | v1 | 56.71183% | — | 60.0000 | 12.0000 | 12.0000 | 94.60% | — |
| blur60 | v2 | — | — | — | — | — | — | No stable geometric alignment |
| scale | v1 | 8.25266% | — | 0.0000 | 2.0000 | 0.0000 | 99.61% | — |
| scale | v2 | 0.00000% | — | 0.0013 | 0.0006 | 0.0013 | 92.09% | — |
| combined | v1 | 10.58060% | — | 3.0000 | 0.0000 | 0.0000 | 95.17% | — |
| combined | v2 | 0.00000% | — | 0.0003 | 0.0062 | 0.0088 | 92.28% | — |
| clean | v1 | 0.00000% | — | 0.0000 | 0.0000 | 0.0000 | 100.00% | — |
| clean | v2 | 0.00000% | — | 0.0000 | 0.0000 | 0.0000 | 97.28% | — |
| hot_pixel | v1 | 0.00051% | — | 0.0000 | 0.0000 | 0.0000 | 100.00% | — |
| hot_pixel | v2 | 0.00000% | — | 0.0000 | 0.0000 | 0.0000 | 97.28% | — |

The 3 px scratch uses a 25-level contrast drop. The 2 px scratch drops 20 levels. Gaussian noise has σ = 12. Exposure multipliers are 1.18 and 0.85. The two translations are (15, 0) and (25, −18) px. A different image and 60° rotation with strong blur test abstention.

## Attribution

Source data © 2019 MVTec Software GmbH. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) is provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [Bergmann, Fauser, Sattlegger and Steger, CVPR 2019](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/05_research_teaching/datasets/mvtec_ad.pdf). This independent non-commercial experiment reports aggregate calculations. No source images, masks or sample identifiers are included.
