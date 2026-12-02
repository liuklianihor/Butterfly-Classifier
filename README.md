# Butterfly Classifier

Educational deep learning project: classification of butterfly species from photos.
Stack: PyTorch, torchvision, scikit-learn, Streamlit.
Data: https://www.kaggle.com/datasets/gpiosenka/butterfly-images40-species

## Run
```bash
./deploy.sh
streamlit run app.py
```

## Structure
- `notebooks/research.ipynb` - data analysis, modeling, evaluation
- `src/` - dataset, model (ResNet18), train, predict, gradcam
- `app.py` - Streamlit prototype
- `models/` - saved weights and metrics
