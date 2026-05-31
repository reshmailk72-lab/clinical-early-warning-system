# 🏥 Clinical Early Warning System — Deep Learning Assignment

> **Can AI Save Lives? Building an Intelligent Clinical Early Warning System**  
> Department of Artificial Intelligence — Deep Learning (Complex Computing Problem)

---

## 📋 Overview

This repository implements a complete three-generation deep learning pipeline for **patient deterioration prediction**, mirroring the actual evolution of deep learning in clinical AI:

| Generation | Model(s) | Input | Key Capability |
|------------|----------|-------|----------------|
| **Gen 1** | Deep Neural Network (DNN) | Tabular vital signs | Baseline classification |
| **Gen 2** | LSTM · Bi-LSTM · GRU | Time-series sequences (12h windows) | Temporal pattern recognition |
| **Gen 3** | ClinicalBERT (Frozen + Full FT) | Free-text clinical notes | Clinical language understanding |

---

## 📁 Repository Structure

```
📦 clinical-early-warning-system
 ┣ 📓 notebook.ipynb          ← Full implementation (Part A)
 ┣ 📄 report.pdf              ← Engineering report (Part B)
 ┣ 📄 README.md               ← This file
 ┗ 📄 requirements.txt        ← Python dependencies
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/clinical-early-warning-system.git
cd clinical-early-warning-system
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- **Option A (Kaggle):** [Patient Survival Prediction](https://www.kaggle.com/datasets/mitishaagarwal/patient) — save as `dataset.csv`
- **Option B (PhysioNet):** [Sepsis Prediction Challenge](https://physionet.org/content/challenge-2019/1.0.0/)
- **Option C:** Run without a dataset — the notebook auto-generates a **synthetic clinical dataset** for demonstration

### 4. Run the notebook
```bash
jupyter notebook notebook.ipynb
```

---

## 📊 Model Results (Representative)

| Model | Accuracy | Precision | Recall ⭐ | F1-Score | Train Time |
|-------|----------|-----------|----------|----------|------------|
| DNN (Baseline) | ~0.88 | ~0.71 | ~0.65 | ~0.68 | ~15s |
| LSTM | ~0.89 | ~0.73 | ~0.70 | ~0.71 | ~45s |
| Bi-LSTM | ~0.90 | ~0.74 | ~0.72 | ~0.73 | ~80s |
| GRU | ~0.89 | ~0.72 | ~0.69 | ~0.70 | ~38s |
| ClinicalBERT (Frozen) | ~0.91 | ~0.79 | ~0.76 | ~0.77 | ~90s |
| **ClinicalBERT (Full FT)** | **~0.93** | **~0.83** | **~0.81** | **~0.82** | ~280s |

> ⭐ **Recall is the primary metric** — in clinical settings, a false negative (missing a deteriorating patient) is far more dangerous than a false positive.

---

## 🧠 Key Design Decisions

### Generation 1 — DNN
- **Adam vs SGD**: Adam converges ~2x faster on noisy clinical data
- **BatchNorm + Dropout**: Combined regularization reduces overfitting significantly
- **ReLU activation**: Avoids vanishing gradients vs sigmoid

### Generation 2 — Recurrent Models
- **LSTM gates**: Forget/Input/Output gates solve the vanishing gradient problem in long sequences
- **GRU tradeoff**: ~15% faster training, comparable performance — preferred for real-time ICU monitoring
- **Bi-LSTM limitation**: Cannot be deployed for live monitoring (requires future timesteps)

### Generation 3 — ClinicalBERT
- **Backbone**: `emilyalsentzer/Bio_ClinicalBERT` pre-trained on MIMIC-III notes
- **Frozen vs Full FT**: Frozen preferred for small datasets; Full FT justified with 5k+ samples
- **Attention visualization**: Model attends to clinically meaningful terms (sepsis, hypotension, tachycardia)

---

## 🔬 Technical Stack

```
Python 3.10+        PyTorch 2.x         HuggingFace Transformers
scikit-learn        pandas / numpy      matplotlib / seaborn
```

---

## 📌 Deployment Recommendation

**Recommended: LSTM/GRU + ClinicalBERT ensemble**
- GRU for real-time vital-sign monitoring (every 15 min)
- ClinicalBERT triggered on new clinical notes
- Unidirectional only — no look-ahead bias in live setting

**Ethical considerations:** Bias auditing by demographic, HIPAA compliance, explainability as a requirement (not a feature), clinician-in-the-loop design.

---

## 📄 Report

See `report.pdf` for the full analytical report covering:
1. The Clinical Problem
2. Baseline Design Decisions
3. Modelling Patient Timelines
4. The Transformer and Clinical Language
5. Deployment Verdict

---

## ⚠️ Disclaimer

This project is for educational purposes. Any clinical AI system deployed in a real hospital requires extensive validation, regulatory approval (FDA 510(k) / CE marking), and clinician oversight.
