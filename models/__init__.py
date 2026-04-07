"""
models/__init__.py — Model registry

Usage
-----
from models import build_model
model = build_model("resnet18", num_classes=10)
"""
from .resnet import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152

MODEL_REGISTRY: dict = {
    # ResNet family
    "resnet18": ResNet18,
    "resnet34": ResNet34,
    "resnet50": ResNet50,
    "resnet101": ResNet101,
    "resnet152": ResNet152,
    # Add more as you port them:
    # "vgg16":       VGG16,
    # "densenet121": DenseNet121,
    # "mobilenet":   MobileNet,
}


def build_model(name: str, **kwargs):
    """
    Instantiate a model by registry name.

    Args:
        name:   key from MODEL_REGISTRY (case-insensitive)
        kwargs: forwarded to the model constructor (e.g. num_classes=100)

    Returns:
        nn.Module
    """
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[key](**kwargs)
