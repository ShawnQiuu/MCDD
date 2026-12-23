# Third-party source provenance

This repository is a reduced, paper-aligned derivative of the authors' MCDD implementation developed within the following upstream research projects:

- ADer: https://github.com/zhangzjn/ADer — framework, configuration system, dataset utilities, trainer infrastructure, optimizer scheduling, and evaluation.
- MambaAD: https://github.com/lewandofskee/MambaAD — state-space decoder and scanning components.
- Mamba: https://github.com/state-spaces/mamba
- PyTorch Geometric: https://github.com/pyg-team/pytorch_geometric
- Efficient Multi-Scale Attention (EMA): https://github.com/YOLOonMe/EMA-attention-module
- ConvNeXt: https://github.com/facebookresearch/ConvNeXt
- timm: https://github.com/huggingface/pytorch-image-models

The repository does not include benchmark datasets, pretrained encoder weights, learned MCDD checkpoints or copies of the published IEEE article. Obtain data and model assets from their authorized sources.

Upstream copyright and license notices, where applicable, remain in force. The repository's existing MIT license applies to original MCDD contributions. Third-party code and the paper figure remain subject to their applicable upstream and publication terms. The framework image reproduces Fig. 2 of the MCDD paper (DOI: 10.1109/TIM.2025.3602566).