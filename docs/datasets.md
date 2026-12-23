# Datasets and evaluation protocol

MCDD follows unified multiclass unsupervised anomaly detection: train one model on the normal images of all categories of a dataset, then evaluate jointly over its categories. The data directories are intentionally excluded from version control.

## MVTec AD

Download the [official MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract all 15 categories under data/mvtec. Keep the original directory structure:

```text
data/mvtec/
  bottle/
    train/good/
    test/good/
    test/<defect_type>/
    ground_truth/<defect_type>/
  cable/
  ...
```

From the repository root:

```bash
python data/gen_benchmark/mvtec.py
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/mcdd/mcdd_mvtec.py -m train
```

## VisA

Download the [official VisA dataset](https://github.com/amazon-science/spot-diff). Extract it to data/visa, retaining the relative image and mask paths in the official split CSV:

```text
data/visa/
  split_csv/1cls.csv
  candle/
    Data/Images/Normal/
    Data/Images/Anomaly/
    Data/Masks/Anomaly/
  pcb1/
  ...
```

From the repository root:

```bash
python data/gen_benchmark/visa.py
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/mcdd/mcdd_visa.py -m train
```

Both metadata generators write meta.json in the corresponding dataset root. VisA uses the official 1-class split. Obtain the datasets under their respective dataset terms; they are not redistributed here. For encoder weights, dependencies and test commands, see the [README](../README.md).

## Evaluation metrics

| Metric | Level |
| --- | --- |
| AU-ROC, AP, F1-max | Image |
| AU-ROC, AP, F1-max, AU-PRO | Pixel |
| mAD-5 | Mean of image/pixel AU-ROC, image/pixel AP and AU-PRO |
| mAD-7 | Mean of the five mAD-5 components and the two F1-max metrics |

The existing evaluator logs the mAD-7 composite as mAD. The paper additionally reports mAD-5, which can be calculated from the corresponding five component metrics.

The two release configuration files use 256×256 images, a frozen ResNet-34 encoder, decoder depths [3, 4, 6, 3], two Hilbert scanning directions, batch size 16, AdamW with learning rate 0.005 and weight decay 1e-4, seed 42, and 1500 epochs. NAFE uses the original source's fixed noise_std=0.3 with attention weighting at training time. The release does not change the model or rerun the full published experiments.
