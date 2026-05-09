# 💧 Water Quality Prediction using Machine Learning

A machine learning project to predict whether water is **safe to drink** based on physicochemical properties.

---

## 📌 Project Overview

Access to safe drinking water is a global challenge. This project uses supervised machine learning algorithms to classify water samples as **potable (safe)** or **non-potable (unsafe)** based on 9 water quality parameters.

---

## 🧪 Dataset

- **Source**: [Kaggle — Water Quality Dataset](https://www.kaggle.com/datasets/adityakadiwal/water-potability)
- **Rows**: 3,276 water samples
- **Features**: 9 physicochemical attributes

| Feature | Description |
|---|---|
| `ph` | pH value (0–14) |
| `Hardness` | Calcium/magnesium concentration (mg/L) |
| `Solids` | Total dissolved solids (ppm) |
| `Chloramines` | Chloramine concentration (ppm) |
| `Sulfate` | Sulfate concentration (mg/L) |
| `Conductivity` | Electrical conductivity (μS/cm) |
| `Organic_carbon` | Total organic carbon (ppm) |
| `Trihalomethanes` | Trihalomethane concentration (μg/L) |
| `Turbidity` | Water clarity (NTU) |
| `Potability` | **Target**: 1 = Safe, 0 = Unsafe |

---

## 🤖 Algorithms Used

| Algorithm | Type |
|---|---|
| Logistic Regression | Linear |
| Decision Tree | Tree-based |
| **Random Forest** | Ensemble ✅ Best |
| SVM | Kernel-based |

---

## 📊 Results

| Model | Accuracy | ROC-AUC | CV Accuracy |
|---|---|---|---|
| Logistic Regression | ~62% | ~66% | ~63% |
| Decision Tree | ~65% | ~65% | ~64% |
| **Random Forest** | **~70%** | **~73%** | **~69%** |
| SVM | ~67% | ~72% | ~66% |

> Results may vary slightly depending on random seed and data version.

---

## 🛠️ Project Structure

```
water-quality-ml/
│
├── water_quality_ml.py       # Main script (EDA + preprocessing + models + plots)
├── water_potability.csv      # Dataset (download from Kaggle)
├── requirements.txt          # Python dependencies
├── water_quality_results.png # Output charts (auto-generated)
└── README.md                 # This file
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/water-quality-ml.git
cd water-quality-ml
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download `water_potability.csv` from [Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability) and place it in the project folder.

> **No dataset?** No problem — the script auto-generates synthetic data so you can run it immediately.

### 4. Run the project
```bash
python water_quality_ml.py
```

---

## 📈 Output Charts

Running the script produces `water_quality_results.png` with 6 panels:
1. Target class distribution
2. Feature correlation heatmap
3. Model accuracy comparison
4. Confusion matrix (best model)
5. ROC curves for all models
6. Feature importance (Random Forest)

---

## 🔑 Key Findings

- **Random Forest** performs best with ~70% accuracy and 0.73 ROC-AUC
- **pH**, **Sulfate**, and **Solids** are the most important features
- Class imbalance (~61% unsafe, ~39% safe) slightly impacts model performance

---

## 🛠️ Technologies

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-orange?logo=scikitlearn)
![Pandas](https://img.shields.io/badge/Pandas-1.5+-green?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.6+-blue)

---

## 👤 Author

**Your Name**
- GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/your-profile)

---

## 📜 License

This project is open source under the [MIT License](LICENSE).
