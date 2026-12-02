# 🦋 Butterfly Classifier

[![English](https://img.shields.io/badge/lang-English-blue.svg)](README.md)
[![Українська](https://img.shields.io/badge/lang-Українська-yellow.svg)](README.ua.md)

An educational deep learning project: upload a photo of a butterfly (or moth) and the app tells you which of 100 species it is, shows how confident it is, and highlights the parts of the image the model used to decide.

**Stack:** PyTorch, torchvision, scikit-learn, Streamlit
**Data:** [Butterfly Images (100 species) on Kaggle](https://www.kaggle.com/datasets/gpiosenka/butterfly-images40-species)

## Results

| Metric | Value |
|---|---|
| Validation accuracy | 96.6% |
| Test accuracy | 97.6% (12 errors out of 500 images) |

## Run
```bash
./deploy.sh # do it once and then you can use only one command below
streamlit run app.py
```

Then open http://localhost:8501 in the browser.

## The data

The dataset contains **100 species** of butterflies and moths, already split into three folders:

| Split | Images | Purpose |
|---|---|---|
| `train` | 12,594 | model training (100-187 images per class) |
| `valid` | 500 | choosing the best epoch |
| `test`  | 500 | final evaluation, used only once (5 images per class) |

All images are 224×224 RGB photos, usually with the insect in the center. The classes are fairly balanced, so no special handling of class imbalance was needed.

## How it works

1. **Transfer learning** - Instead of training a CNN from scratch, we take a **ResNet18** pretrained on ImageNet (it already knows edges, textures and shapes) and replace its last layer with one for our 100 classes.
2. **Two-phase training:**
   - Phase 1 (3 epochs): only the new last layer is trained.
   - Phase 2 (7 epochs): the whole network is fine-tuned with a 10× smaller learning rate.
3. **Augmentation** on the training set only: random crop, horizontal flip and slight color jitter, so the model does not just memorize the photos.
4. **Model selection** - The weights from the epoch with the best validation accuracy are saved; the test set is evaluated just once at the end.
5. **Inference** - The Streamlit app loads the saved model, returns the top-3 predictions with probabilities and optionally explains the decision.

## App features

- **Top-3 predictions** with probabilities, not just a single answer.
- **Grad-CAM heatmap** - Shows which regions of the photo influenced the prediction most, so the result is not a black box (e.g. wing pattern vs. background).
- **Confidence threshold** - A slider in the sidebar lets the user decide how sure the model must be. Below the threshold the app says "not sure" instead of giving a possibly wrong answer.

## Design decisions

- **One model on purpose** - ResNet18 is small, fast on a CPU and already accurate enough, so a bigger architecture would add complexity without a clear benefit for a project of this size.
- **Pretrained weights** instead of training from scratch, much higher accuracy with far less data and time.
- **Plain scripts + a notebook** - The research (analysis, modeling, evaluation) lives in the notebook; the reusable code is in `src/` and is used by both the training script and the app.
- **Streamlit** for fast prototyping of the interface without a separate frontend.

## Structure
- `notebooks/research.ipynb` - data analysis, modeling, evaluation
- `src/` - dataset, model (ResNet18), train, predict, gradcam
- `app.py` - Streamlit prototype
- `models/` - saved weights and metrics

## Limitations

- Most mistakes happen between **visually similar species**, for example Danaid Eggfly and Great Eggfly, Garden Tiger Moth and Banded Tiger Moth, or Milbert's Tortoiseshell and Mourning Cloak. Most other species are classified almost perfectly.
- The test set has only 5 images per class, so **per-class metrics are noisy**, because one error changes a class score by 20 percentage points.
- The dataset consists of **clean, uniformly sized photos**. On blurry, distant or partially hidden insects in real-world photos, accuracy will likely be lower. That is why the app shows the top-3 predictions and has a confidence threshold.
- The model knows **only these 100 species**. Any other insect (or a non-insect photo) will still be assigned to one of them, possibly with high confidence.
