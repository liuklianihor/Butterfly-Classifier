#!/bin/bash

pip install -r requirements.txt
kaggle datasets download -d gpiosenka/butterfly-images40-species -p data --unzip
python src/train.py
