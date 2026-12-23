from torchvision import transforms
from . import TRANSFORMS

# These are the exact torchvision classes selected by both experiment configurations.
for name in ('Resize', 'CenterCrop', 'ToTensor', 'Normalize', 'Compose'):
    TRANSFORMS.register_module(getattr(transforms, name), name=name)
