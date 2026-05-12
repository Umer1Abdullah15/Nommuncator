# SLD-ConvNet: Sign Language Digit Recognition with CNN & Hyperparameter Sweep

A full deep-learning training pipeline for classifying **hand-signed digits (0–9)** from the [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset). The project explores a custom Convolutional Neural Network (ConvNet) architecture with an automated **hyperparameter grid-search**, data augmentation, early stopping, and comprehensive evaluation (confusion matrix, classification report, AUC-ROC curves).

---

## 📁 Project Structure

```
SLD-ConvNet/
├── SLD_ConvNet_Assignment_Training_Script.py   # Baseline training pipeline + hyperparameter sweep
├── train_augmented.py                          # Augmented & deeper CNN training variant
├── evaluate.py                                 # Standalone evaluation on a saved model
├── inference.py                                # Single-image inference script
├── confusion_matrix.png                        # Sample confusion matrix output
├── Sign-Language-Digits-Dataset-master/        # Dataset directory (not tracked in git)
├── outputs/                                    # Run artifacts from baseline training (not tracked)
└── outputs_aug/                                # Run artifacts from augmented training (not tracked)
```

---

## 🧠 Model Architecture

Both scripts build a **custom ConvNet** using TensorFlow / Keras:

| Layer Group | Baseline | Augmented |
|---|---|---|
| Conv Block 1 | Conv2D(32) → BN → ReLU → MaxPool | Same |
| Conv Block 2 | Conv2D(64) → BN → ReLU → MaxPool | Same |
| Conv Block 3 | Conv2D(128) → BN → ReLU → MaxPool | Same |
| Conv Block 4 | — | Conv2D(256) → BN → ReLU → MaxPool |
| Head | GAP → Dropout → Dense(128) → Softmax(10) | Same |
| Data Aug. | None | RandomFlip · RandomRotation · RandomZoom · RandomBrightness |

All models use **L2 regularization** and **Dropout** as tunable hyperparameters.

---

## ⚙️ Hyperparameter Grid

The sweep runs over the full Cartesian product of:

| Parameter | Baseline values | Augmented values |
|---|---|---|
| Learning rate | `1e-3`, `5e-4` | `1e-4`, `5e-5` |
| Dropout rate | `0.2`, `0.4` | `0.3`, `0.4` |
| L2 regularization | `0.0`, `1e-4` | `0.0`, `1e-4` |
| Batch size | `64` | `64` |
| Max epochs | `30` | `80` |
| Early-stopping patience | `5` | `10` |

Each trial saves its best model checkpoint (`.keras` / `.h5`), training history JSON, and a `results.csv` summary.

---

## 🚀 Getting Started

### 1. Clone & set up environment

```bash
git clone https://github.com/<your-username>/SLD-ConvNet.git
cd SLD-ConvNet
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
pip install tensorflow scikit-learn matplotlib seaborn pandas
```

### 2. Prepare the dataset

Download the [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset) and place it so the structure looks like:

```
Sign-Language-Digits-Dataset-master/
└── Dataset/
    ├── 0/   ← class folders
    ├── 1/
    ...
    └── 9/
```

### 3. Run the baseline training sweep

```bash
python SLD_ConvNet_Assignment_Training_Script.py \
  --data_dir Sign-Language-Digits-Dataset-master/Dataset \
  --epochs 30 \
  --batch_size 64 \
  --out_root outputs
```

### 4. Run the augmented training sweep

```bash
python train_augmented.py \
  --data_dir Sign-Language-Digits-Dataset-master/Dataset \
  --epochs 80 \
  --batch_size 64 \
  --out_root outputs_aug
```

Each run creates a timestamped folder inside `outputs/` or `outputs_aug/`:

```
outputs/YYYYMMDD-HHMMSS/
├── models/          # Best checkpoint per trial
├── plots/           # Confusion matrices & ROC curves per trial
├── results.csv      # Aggregated metrics for all trials
└── history_*.json   # Per-epoch loss/accuracy for each trial
```

---

## 📊 Evaluation

Evaluate any saved model checkpoint against the test split:

```bash
python evaluate.py \
  --model outputs/YYYYMMDD-HHMMSS/models/trial1_bs64_lr0.001_do0.2_l20.0.keras \
  --data_dir Sign-Language-Digits-Dataset-master/Dataset
```

Outputs:
- Test accuracy & loss
- Full classification report (Precision / Recall / F1 per class)
- Confusion matrix saved to `confusion_matrix.png`
- Macro-averaged AUC-ROC

---

## 🔍 Inference

Run a single prediction on any 64×64 hand-sign image:

```bash
python inference.py \
  --model outputs/YYYYMMDD-HHMMSS/models/<best_trial>.keras \
  --image path/to/your/image.jpg
```

---

## 📈 Sample Results

![Confusion Matrix](confusion_matrix.png)

The baseline sweep produced **8 trials** (2 LRs × 2 dropouts × 2 L2 values). Full per-trial metrics are stored in `results.csv` inside each run folder.

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| TensorFlow / Keras | Model definition, training, callbacks |
| scikit-learn | Confusion matrix, classification report, AUC-ROC |
| Matplotlib / Seaborn | Training curves, heatmaps, ROC plots |
| Pandas | Results aggregation (`results.csv`) |
| NumPy | Numerical operations |

---

## 📝 License

This project is submitted as **Gen AI – Assignment 01** for academic purposes. The Sign Language Digits Dataset is credited to [Arda Mavi](https://github.com/ardamavi/Sign-Language-Digits-Dataset).
