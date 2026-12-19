"""Image preprocessing shared by training, evaluation and the web app.

Why one module: if the API resized or normalised images differently from the
training pipeline, the served scores would silently differ from the evaluated
ones. Every code path that turns an image into a tensor goes through
`preprocess_image` (plus optional augmentation during training only).

The MedIMeta fundus images are already centre-cropped to a square and resized
to 224x224 with bicubic interpolation, so for dataset images the crop and
resize below are no-ops. For uploads they reproduce the dataset's recipe.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

IMAGE_SIZE = 224
# ImageNet statistics, used for ALL runs (also the from-scratch baseline) so
# that the only difference between E0 and E1 is the model.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ImageSource = Union[str, Path, bytes, Image.Image]


def load_rgb(source: ImageSource) -> Image.Image:
    """Open an image from a path, raw bytes or PIL image and convert it to RGB."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)
    img.load()  # force a full decode so corrupt files fail here, not later
    return img.convert("RGB")


def center_crop_square(img: Image.Image) -> Image.Image:
    """Crop the largest centred square, as MedIMeta did."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def resize_to_model(img: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    """Bicubic resize to size x size (skipped if already that size)."""
    if img.size == (size, size):
        return img
    return img.resize((size, size), Image.BICUBIC)


def to_model_pil(source: ImageSource) -> Image.Image:
    """RGB -> centre square crop -> 224x224 bicubic. Returns a PIL image."""
    return resize_to_model(center_crop_square(load_rgb(source)))


def normalize_tensor(img: Image.Image) -> torch.Tensor:
    """PIL (224x224 RGB) -> float tensor [3,224,224], ImageNet-normalised."""
    t = TF.to_tensor(img)
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


def preprocess_image(source: ImageSource) -> torch.Tensor:
    """The single serving/evaluation transform: returns a [3,224,224] tensor."""
    return normalize_tensor(to_model_pil(source))


def build_augmentation() -> transforms.Compose:
    """Training-only augmentation, applied to the 224x224 PIL image.

    Kept mild on purpose: colour carries disease information in fundus images
    (e.g. haemorrhages, exudates, pallor), so brightness/contrast change by at
    most 10% and hue/saturation are not changed at all. Geometry: horizontal
    flip (diseases here are not side-specific), rotation up to 10 degrees,
    shift up to 5% and scale 0.95-1.05.
    """
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05),
                                interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ])


def denormalize(t: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalisation (for display), returns values in [0,1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=t.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=t.device).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1)
