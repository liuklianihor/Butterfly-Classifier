"""Grad-CAM: shows what the model is looking at."""
import numpy as np
import torch.nn.functional as F
from matplotlib import cm
from PIL import Image


def grad_cam(model, layer, x, class_idx=None):
    store = {}

    def fwd_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    h = layer.register_forward_hook(fwd_hook)
    model.eval()
    model.zero_grad()
    logits = model(x)
    class_idx = int(logits.argmax(1)) if class_idx is None else class_idx
    logits[0, class_idx].backward()
    h.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def overlay(img: Image.Image, cam: np.ndarray, alpha=0.45):
    img = img.convert("RGB").resize(cam.shape[::-1])
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray((np.array(img) * (1 - alpha) + heat * alpha).astype(np.uint8))
