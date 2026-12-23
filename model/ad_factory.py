from timm.models._registry import _model_entrypoints
from . import MODEL

# Use the same registered timm ResNet-34 entry point as ADer.
MODEL.register_module(_model_entrypoints['resnet34'], 'timm_resnet34')
