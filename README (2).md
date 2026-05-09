# AI 100 Midterm Project — Handwritten Digit Recognition

## Overview
A deep learning classification project comparing a **Multilayer Perceptron (MLP)** and a **Convolutional Neural Network (CNN)** on the sklearn Digits dataset (1,797 handwritten digit images, 10 classes).

## Results

| Model | Test Accuracy | Parameters |
|-------|-------------|------------|
| MLP (Baseline) | **97.41%** | 59,978 |
| CNN | **98.52%** | 28,810 |

## Repository Structure
```
.
├── train_model.py        # Full training script (MLP + CNN)
├── report.pdf            # Project report
├── README.md             # This file
└── figures/
    ├── sample_images.png
    ├── training_curves.png
    ├── confusion_matrices.png
    └── f1_comparison.png
```

## How to Run

```bash
pip install tensorflow scikit-learn matplotlib numpy
python train_model.py
```

No external dataset download required — the Digits dataset is bundled with scikit-learn.

## Dependencies
- Python 3.8+
- TensorFlow 2.x
- scikit-learn
- NumPy
- Matplotlib

## Project Description
- **Problem:** 10-class classification of 8×8 pixel handwritten digit images
- **Dataset:** sklearn Digits (1,797 samples, balanced classes)
- **Models:** MLP (3 hidden layers) and CNN (2 conv layers + GAP)
- **Training:** Adam optimizer, categorical cross-entropy loss, early stopping
