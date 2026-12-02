import torch
from PIL import Image

from dataset import get_transforms
from gradcam import grad_cam, overlay
from model import build_model, gradcam_layer


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]


def preprocess(img: Image.Image):
    return get_transforms(False)(img.convert("RGB")).unsqueeze(0)


def predict(model, classes, img: Image.Image, topk=3):
    with torch.no_grad():
        probs = torch.softmax(model(preprocess(img)), dim=1)[0]
    p, idx = probs.topk(topk)
    return [(classes[i], float(v)) for v, i in zip(p, idx)]


def explain(model, img: Image.Image):
    cam = grad_cam(model, gradcam_layer(model), preprocess(img))
    return overlay(img, cam)
