# MCDD: Manifold-Constrained Dynamic Decoupling Learning

Official implementation of **Manifold-Constrained Dynamic Decoupling Learning for Unsupervised Multiclass Anomaly Detection**, IEEE Transactions on Instrumentation and Measurement, vol. 74, Art. no. 2546611, 2025.

[IEEE TIM paper](https://doi.org/10.1109/TIM.2025.3602566) | [Dataset preparation](docs/datasets.md) | [Citation](#citation)

MCDD is a feature-reconstruction framework for unified, unsupervised multiclass industrial anomaly detection. One model is trained on normal images from all categories of a dataset, without category-specific retraining. MCDD constrains the normal feature manifold through a frozen ResNet-34 encoder, attentive multiscale refinement and a hybrid global-local reconstruction decoder.

## Framework

<p align="center">
  <img src="assets/mcdd_framework.png" alt="MCDD framework with CHAB, NAFE and HPR-Decoder" width="100%">
</p>

*Architecture from Fig. 2 of the [IEEE TIM paper](https://doi.org/10.1109/TIM.2025.3602566): (a) MCDD, (b) HPR-Decoder, (c) CHAB, and (d) NAFE.*

- **CHAB (Cross-Hierarchy Attentive Bottleneck):** refines and aggregates multiscale encoder features with channel-spatial attention and cross-hierarchy fusion.
- **NAFE (Noise-Augmented Feature Expansion):** upsamples decoder features and injects spatially attention-weighted Gaussian noise during training.
- **HPR-Decoder (Hybrid Perception Reasoning Decoder):** combines global state-space reasoning with multiscale local graph attention to reconstruct normal features.

The released model preserves the original feature reconstruction and training logic. In this source, NAFE uses a fixed **noise_std=0.3** and a learnable spatial attention gate. The HPR fusion unit combines its branches by concatenation, 1×1 convolution and residual addition. These implementation details are retained rather than retroactively changing the model to match a textual description or an ablation setting.

## Published results

The following values (in %) are transcribed from Table I of the paper. They are the published results, not newly measured results from this reorganized repository.

| Dataset | Image AU-ROC | Image AP | Image F1-max | Pixel AU-ROC | Pixel AP | Pixel F1-max | AU-PRO | mAD-5 | mAD-7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MVTec AD | 98.5 | 99.5 | 97.6 | 97.8 | 57.5 | 59.7 | 93.2 | 89.3 | 86.3 |
| VisA | 94.7 | 95.2 | 90.6 | 98.4 | 39.3 | 44.0 | 91.0 | 83.7 | 79.0 |

The paper reports 24.7M parameters and 7.4G FLOPs. Please refer to the paper for the comparison protocol, ablations and per-category results.

## Code release

The MVTec AD and VisA model, configurations, dataset preparation, training and evaluation code are available in this repository. The independent release retains the original model computation and experiment settings; it has been statically checked and its dataset/configuration paths have been tested on small fixtures. Full CUDA training and published benchmark reproduction have not been rerun for this release. No dataset, learned MCDD checkpoint, or experiment logs are included.

## Repository structure

```text
MCDD/
├── model/
│   ├── mcdd.py                 # MCDD, CHAB, NAFE and HPR-Decoder
│   ├── ad_factory.py          # ResNet-34 registration
│   └── pretrain/              # Place the encoder weights here
├── configs/
│   ├── __base__/
│   └── mcdd/
│       ├── mcdd_mvtec.py
│       └── mcdd_visa.py
├── data/
│   ├── ad_dataset.py
│   └── gen_benchmark/
│       ├── mvtec.py
│       └── visa.py
├── trainer/
│   ├── mcdd_trainer.py
│   └── _base_trainer.py
├── loss/
├── optim/
├── util/
├── requirements.txt
├── requirements-cuda.txt
├── run.py
└── run.sh
```

## Installation

Use a Linux system with an NVIDIA CUDA GPU. The original experiments used a single Tesla V100. If the original training environment is available, reuse it to ensure the same versions of PyTorch, Mamba, CUDA and PyG.

The upstream ADer setup specifies Python/PyTorch-compatible dependencies including PyTorch 2.1.2, torchvision 0.16.2, CUDA 11.8 and timm 0.8.15.dev0. The following is a starting point rather than a fully validated environment lockfile:

```bash
conda create -n mcdd python=3.9 -y
conda activate mcdd
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install packaging ninja wheel
pip install causal-conv1d --no-build-isolation
pip install mamba-ssm --no-build-isolation
```

For the CUDA extensions, use versions/wheels compatible with the installed PyTorch and CUDA toolkit; check the installation guidance from [Mamba](https://github.com/state-spaces/mamba), [MambaAD](https://github.com/lewandofskee/MambaAD), and [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/). The separate requirements-cuda.txt records those CUDA package dependencies. The versions of compiled extensions used in the original experiments should be recovered from the original environment (e.g., pip freeze) when exact environment reproduction is required. Do not silently upgrade PyTorch to satisfy a newer Mamba release.

The original two configurations use the standard evaluator, not the optional adeval CUDA evaluator.

## Data preparation

Run all commands from the repository root.

### MVTec AD

Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract its 15 classes to data/mvtec:

```text
data/mvtec/
├── bottle/
│   ├── train/good/
│   ├── test/good/
│   ├── test/<defect>/
│   └── ground_truth/<defect>/
├── cable/
└── ...                        # all 15 classes
```

Generate the original ADer-compatible metadata:

```bash
python data/gen_benchmark/mvtec.py
```

### VisA

Download [VisA](https://github.com/amazon-science/spot-diff) and extract the dataset to data/visa, preserving the official paths and split CSV:

```text
data/visa/
├── split_csv/
│   └── 1cls.csv
├── pcb1/
├── pcb2/
└── ...                        # all 12 classes
```

The metadata generator reads the official 1-class split and retains its train/test assignment and image/mask paths.

```bash
python data/gen_benchmark/visa.py
```

Each script creates meta.json in its corresponding dataset directory. The two experiments use a single unified model across all categories.

## Pretrained encoder

Place the ImageNet-pretrained ResNet-34 checkpoint at:

```text
model/pretrain/resnet34-43635321.pth
```

```bash
wget -O model/pretrain/resnet34-43635321.pth https://download.pytorch.org/models/resnet34-43635321.pth
```

The SHA-256 of the encoder file used in the local source project is:

```text
436353219a11d07c7c74cf1a686ed3b02f6c954d4c7863e2046822e047c6f246
```

The encoder is frozen throughout training. The pretrained encoder and learned MCDD checkpoints are not bundled in this repository.

## Training

MVTec AD:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/mcdd/mcdd_mvtec.py -m train
```

VisA:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/mcdd/mcdd_visa.py -m train
```

Alternatively, use the single-GPU launcher:

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh mvtec train
CUDA_VISIBLE_DEVICES=0 bash run.sh visa train
```

The configurations retain the original experimental settings:

| Setting | MVTec AD | VisA |
| --- | --- | --- |
| Input size | 256 × 256 | 256 × 256 |
| Encoder | Frozen ResNet-34 | Frozen ResNet-34 |
| Decoder depths | [3, 4, 6, 3] | [3, 4, 6, 3] |
| Scan type / directions | Hilbert / 2 | Hilbert / 2 |
| Training / test batch size | 16 / 16 | 16 / 16 |
| Optimizer | AdamW | AdamW |
| Learning rate | 0.005 | 0.005 |
| Weight decay | 1e-4 | 1e-4 |
| Training epochs | 1500 | 1500 |
| Random seed | 42 | 42 |
| Feature loss | Sum of per-level MSE × 5 | Sum of per-level MSE × 5 |

Logs and checkpoints are written to runs/. The trainer saves net.pth (model state dict) and ckpt.pth (including optimizer, scheduler, and training state).

## Evaluation

Set the path to a trained MCDD checkpoint. Use the same dataset configuration as training:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/mcdd/mcdd_mvtec.py -m test model.kwargs.checkpoint_path=runs/YOUR_MVTEC_RUN/net.pth
CUDA_VISIBLE_DEVICES=0 python run.py -c configs/mcdd/mcdd_visa.py -m test model.kwargs.checkpoint_path=runs/YOUR_VISA_RUN/net.pth
```

To save anomaly visualizations, append vis=True to the corresponding command.

The evaluator reports image- and pixel-level AUROC, AP and F1-max, together with pixel-level AU-PRO. The mAD field in the original implementation is the average of these seven metrics (mAD-7). The paper's mAD-5 can be calculated from the two AUROC values, two AP values and AU-PRO.

## Citation

If you find this work useful, please cite:

```bibtex
@article{qiu2025mcdd,
  title   = {Manifold-Constrained Dynamic Decoupling Learning for Unsupervised Multiclass Anomaly Detection},
  author  = {Qiu, Shuang and Zhao, Guangzhe and Wang, Xueping and Yan, Feihu and Lin, Benwang},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  year    = {2025},
  volume  = {74},
  pages   = {2546611},
  doi     = {10.1109/TIM.2025.3602566}
}
```

## Acknowledgments

The training and evaluation framework is adapted from [ADer](https://github.com/zhangzjn/ADer), and the state-space scanning and decoder implementation build on [MambaAD](https://github.com/lewandofskee/MambaAD). We thank their authors and the authors of the underlying Mamba, GAT, EMA, ConvNeXt and ResNet components. See NOTICE.md for source provenance.

## License

See the repository's [MIT License](LICENSE) for MCDD's original contributions and [NOTICE.md](NOTICE.md) for upstream source provenance and applicable third-party terms. The paper figure is credited to the published IEEE TIM article; its inclusion does not change the article or figure's applicable rights.
