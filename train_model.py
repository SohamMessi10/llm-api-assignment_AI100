"""
Deep Learning Midterm Project
Problem: Handwritten Digit Recognition (10-class classification)
Dataset: sklearn Digits Dataset (1,797 samples, 8x8 grayscale images)
Models:  (1) Baseline MLP   (2) CNN
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json, warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score

tf.random.set_seed(42)
np.random.seed(42)

print("=" * 62)
print("  Handwritten Digit Recognition — MLP vs CNN")
print("=" * 62)

# 1. Load
print("\n[1/6] Loading sklearn Digits dataset...")
digits = load_digits()
X, y = digits.data, digits.target
print(f"  Total samples  : {X.shape[0]:,}")
print(f"  Image shape    : 8 x 8 pixels (64 features flattened)")
print(f"  Classes        : {sorted(set(y))}")
unique, counts = np.unique(y, return_counts=True)
print(f"  Class counts   : min={counts.min()}, max={counts.max()}, mean={counts.mean():.1f}")

# 2. Preprocess
print("\n[2/6] Preprocessing...")
X_norm = X / 16.0
lb = LabelBinarizer()
y_oh = lb.fit_transform(y)
X_tr,  X_tmp, y_tr,  y_tmp = train_test_split(X_norm, y_oh, test_size=0.30, random_state=42, stratify=y)
X_val, X_te,  y_val, y_te  = train_test_split(X_tmp,  y_tmp, test_size=0.50, random_state=42)
Xc_tr  = X_tr.reshape(-1,8,8,1)
Xc_val = X_val.reshape(-1,8,8,1)
Xc_te  = X_te.reshape(-1,8,8,1)
print(f"  Train : {len(X_tr):,}  |  Val : {len(X_val):,}  |  Test : {len(X_te):,}")

# 3. Sample images
print("\n[3/6] Saving sample images figure...")
fig, axes = plt.subplots(2, 10, figsize=(14, 3.2))
fig.suptitle("Sample Images from the Digits Dataset (One per Class, Two Views)", fontsize=11, fontweight='bold')
for cls in range(10):
    idx = np.where(y == cls)[0][:2]
    for row, i in enumerate(idx):
        axes[row, cls].imshow(digits.images[i], cmap='gray_r')
        axes[row, cls].set_title(f'"{cls}"', fontsize=8)
        axes[row, cls].axis('off')
plt.tight_layout()
plt.savefig("/home/claude/sample_images.png", dpi=150, bbox_inches='tight')
plt.close()

# 4. MLP
print("\n[4/6] Training MLP...")
mlp = keras.Sequential([
    layers.Input(shape=(64,)),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
], name="MLP")
mlp.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
mlp.summary()
hist_mlp = mlp.fit(X_tr, y_tr, epochs=80, batch_size=32,
                   validation_data=(X_val, y_val), verbose=1,
                   callbacks=[keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True)])
loss_mlp, acc_mlp = mlp.evaluate(X_te, y_te, verbose=0)
print(f"  MLP Test Accuracy : {acc_mlp*100:.2f}%")

# 5. CNN
print("\n[5/6] Training CNN...")
cnn = keras.Sequential([
    layers.Input(shape=(8,8,1)),
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
], name="CNN")
cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
cnn.summary()
hist_cnn = cnn.fit(Xc_tr, y_tr, epochs=80, batch_size=32,
                   validation_data=(Xc_val, y_val), verbose=1,
                   callbacks=[keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True)])
loss_cnn, acc_cnn = cnn.evaluate(Xc_te, y_te, verbose=0)
print(f"  CNN Test Accuracy : {acc_cnn*100:.2f}%")

# 6. Figures
print("\n[6/6] Generating result figures...")
y_te_labels = np.argmax(y_te, axis=1)
yp_mlp = np.argmax(mlp.predict(X_te,  verbose=0), axis=1)
yp_cnn = np.argmax(cnn.predict(Xc_te, verbose=0), axis=1)

print("\n--- MLP Classification Report ---")
print(classification_report(y_te_labels, yp_mlp))
print("\n--- CNN Classification Report ---")
print(classification_report(y_te_labels, yp_cnn))

cm_mlp = confusion_matrix(y_te_labels, yp_mlp)
cm_cnn = confusion_matrix(y_te_labels, yp_cnn)

# Training curves
ep_mlp = range(1, len(hist_mlp.history['accuracy'])+1)
ep_cnn = range(1, len(hist_cnn.history['accuracy'])+1)
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("Training Curves — MLP vs CNN", fontsize=14, fontweight='bold')
axes[0,0].plot(ep_mlp, hist_mlp.history['accuracy'],     'b-', label='Train', lw=1.5)
axes[0,0].plot(ep_mlp, hist_mlp.history['val_accuracy'], 'r--',label='Val',   lw=1.5)
axes[0,0].set_title('MLP — Accuracy'); axes[0,0].set_xlabel('Epoch'); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)
axes[0,1].plot(ep_mlp, hist_mlp.history['loss'],         'b-', label='Train', lw=1.5)
axes[0,1].plot(ep_mlp, hist_mlp.history['val_loss'],     'r--',label='Val',   lw=1.5)
axes[0,1].set_title('MLP — Loss'); axes[0,1].set_xlabel('Epoch'); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)
axes[1,0].plot(ep_cnn, hist_cnn.history['accuracy'],     'b-', label='Train', lw=1.5)
axes[1,0].plot(ep_cnn, hist_cnn.history['val_accuracy'], 'r--',label='Val',   lw=1.5)
axes[1,0].set_title('CNN — Accuracy'); axes[1,0].set_xlabel('Epoch'); axes[1,0].legend(); axes[1,0].grid(alpha=0.3)
axes[1,1].plot(ep_cnn, hist_cnn.history['loss'],         'b-', label='Train', lw=1.5)
axes[1,1].plot(ep_cnn, hist_cnn.history['val_loss'],     'r--',label='Val',   lw=1.5)
axes[1,1].set_title('CNN — Loss'); axes[1,1].set_xlabel('Epoch'); axes[1,1].legend(); axes[1,1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/training_curves.png", dpi=150, bbox_inches='tight')
plt.close()

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Confusion Matrices — Test Set", fontsize=13, fontweight='bold')
for ax, cm, title in zip(axes, [cm_mlp, cm_cnn], ['MLP', 'CNN']):
    im = ax.imshow(cm, cmap='Blues', vmin=0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(range(10)); ax.set_yticklabels(range(10))
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(f'{title} (Test Acc={cm.diagonal().sum()/cm.sum()*100:.2f}%)')
    for i in range(10):
        for j in range(10):
            v = cm[i,j]
            ax.text(j, i, str(v), ha='center', va='center', fontsize=7,
                    color='white' if v > cm.max()*0.55 else 'black')
plt.tight_layout()
plt.savefig("/home/claude/confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()

# Per-class F1
f1_mlp = f1_score(y_te_labels, yp_mlp, average=None)
f1_cnn = f1_score(y_te_labels, yp_cnn, average=None)
x = np.arange(10); w = 0.35
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x - w/2, f1_mlp, w, label='MLP', color='steelblue', alpha=0.85)
ax.bar(x + w/2, f1_cnn, w, label='CNN', color='coral',     alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels([f'Digit {i}' for i in range(10)], rotation=30)
ax.set_ylabel('F1 Score'); ax.set_ylim(0, 1.05)
ax.set_title('Per-Class F1 Score — MLP vs CNN'); ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/f1_comparison.png", dpi=150, bbox_inches='tight')
plt.close()

metrics = {
    "mlp": {
        "test_accuracy": float(acc_mlp),
        "test_loss": float(loss_mlp),
        "epochs_ran": len(hist_mlp.history['accuracy']),
        "train_acc": [float(v) for v in hist_mlp.history['accuracy']],
        "val_acc":   [float(v) for v in hist_mlp.history['val_accuracy']],
        "f1_per_class": f1_mlp.tolist(),
        "confusion_matrix": cm_mlp.tolist(),
    },
    "cnn": {
        "test_accuracy": float(acc_cnn),
        "test_loss": float(loss_cnn),
        "epochs_ran": len(hist_cnn.history['accuracy']),
        "train_acc": [float(v) for v in hist_cnn.history['accuracy']],
        "val_acc":   [float(v) for v in hist_cnn.history['val_accuracy']],
        "f1_per_class": f1_cnn.tolist(),
        "confusion_matrix": cm_cnn.tolist(),
    }
}
with open("/home/claude/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\n" + "=" * 62)
print(f"  MLP Final Test Accuracy : {acc_mlp*100:.2f}%")
print(f"  CNN Final Test Accuracy : {acc_cnn*100:.2f}%")
print("  Figures: sample_images.png, training_curves.png,")
print("           confusion_matrices.png, f1_comparison.png")
print("=" * 62)
