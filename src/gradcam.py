"""Grad-CAM: shows what the model is looking at."""
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def grad_cam(model, layer, x, class_idx=None):
    """Returns a (H, W) float array in [0, 1] for the first image in the batch x."""
    model.eval()
    targets = None if class_idx is None else [ClassifierOutputTarget(class_idx)]
    with GradCAM(model=model, target_layers=[layer]) as cam:
        return cam(input_tensor=x, targets=targets)[0]


def overlay(img: Image.Image, cam: np.ndarray, alpha=0.45):
    img = img.convert("RGB").resize(cam.shape[::-1])
    rgb = np.array(img, dtype=np.float32) / 255.0
    return Image.fromarray(
        show_cam_on_image(rgb, cam, use_rgb=True, image_weight=1 - alpha)
    )