"""
Water Quality Prediction using Machine Learning
================================================
Predicts whether water is safe to drink based on physicochemical properties.
Dataset: Water Quality dataset (potability prediction)
Algorithms: Random Forest, Logistic Regression, SVM, Decision Tree
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. LOAD & EXPLORE DATA
# ─────────────────────────────────────────────
def load_data(filepath="water_potability.csv"):
    """Load dataset. Falls back to synthetic demo data if file not found."""
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    except FileNotFoundError:
        print("⚠️  Dataset not found — generating synthetic demo data...")
        df = generate_demo_data()
    return df


def generate_demo_data(n=3000):
    """Generate realistic synthetic water quality data for demo purposes."""
    np.random.seed(42)
    data = {
        "ph":              np.random.normal(7.0, 1.5, n).clip(0, 14),
        "Hardness":        np.random.normal(196, 32, n).clip(0, None),
        "Solids":          np.random.normal(22014, 8768, n).clip(0, None),
        "Chloramines":     np.random.normal(7.1, 1.6, n).clip(0, None),
        "Sulfate":         np.random.normal(333, 41, n).clip(0, None),
        "Conductivity":    np.random.normal(426, 80, n).clip(0, None),
        "Organic_carbon":  np.random.normal(14, 3.3, n).clip(0, None),
        "Trihalomethanes": np.random.normal(66, 16, n).clip(0, None),
        "Turbidity":       np.random.normal(3.97, 0.78, n).clip(0, None),
    }
    df = pd.DataFrame(data)
    # Simple rule-based labelling for demo
    score = (
        ((df["ph"] >= 6.5) & (df["ph"] <= 8.5)).astype(int) +
        (df["Turbidity"] < 4).astype(int) +
        (df["Chloramines"] < 8).astype(int) +
        (df["Solids"] < 20000).astype(int)
    )
    df["Potability"] = (score >= 3).astype(int)
    # Introduce some missing values (realistic)
    for col in ["ph", "Sulfate", "Trihalomethanes"]:
        idx = np.random.choice(n, size=int(n * 0.08), replace=False)
        df.loc[idx, col] = np.nan
    return df


def explore_data(df):
    print("\n" + "="*55)
    print("          EXPLORATORY DATA ANALYSIS")
    print("="*55)
    print("\n📋 First 5 rows:")
    print(df.head())
    print(f"\n📊 Shape: {df.shape}")
    print("\n🔍 Missing values per column:")
    print(df.isnull().sum())
    print(f"\n🎯 Target distribution (Potability):")
    print(df["Potability"].value_counts())
    print(f"\n  Safe (1): {df['Potability'].sum()} samples")
    print(f"  Unsafe (0): {(df['Potability']==0).sum()} samples")
    print("\n📈 Statistical summary:")
    print(df.describe().round(2))


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df):
    print("\n" + "="*55)
    print("              PREPROCESSING")
    print("="*55)

    features = [c for c in df.columns if c != "Potability"]
    X = df[features]
    y = df["Potability"]

    # Impute missing values with median
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=features)
    print(f"✅ Missing values imputed (median strategy)")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"✅ Train size: {X_train_sc.shape[0]}, Test size: {X_test_sc.shape[0]}")
    return X_train_sc, X_test_sc, y_train, y_test, features


# ─────────────────────────────────────────────
# 3. TRAIN & EVALUATE MODELS
# ─────────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM":                 SVC(probability=True, random_state=42),
    }

    results = {}
    print("\n" + "="*55)
    print("           MODEL TRAINING & EVALUATION")
    print("="*55)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        acc     = accuracy_score(y_test, y_pred)
        roc     = roc_auc_score(y_test, y_proba)
        cv      = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()

        results[name] = {
            "model": model,
            "accuracy": acc,
            "roc_auc": roc,
            "cv_accuracy": cv,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }
        print(f"\n🔹 {name}")
        print(f"   Accuracy:    {acc:.4f}")
        print(f"   ROC-AUC:     {roc:.4f}")
        print(f"   CV Accuracy: {cv:.4f}")
        print(classification_report(y_test, y_pred,
                                    target_names=["Unsafe", "Safe"],
                                    zero_division=0))
    return results


# ─────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────
def visualise(df, results, features, y_test):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Water Quality ML — Analysis Dashboard", fontsize=16, fontweight="bold")
    palette = {"Safe": "#2ecc71", "Unsafe": "#e74c3c"}

    # (a) Target distribution
    ax = axes[0, 0]
    counts = df["Potability"].value_counts()
    ax.bar(["Unsafe (0)", "Safe (1)"], counts.values,
           color=["#e74c3c", "#2ecc71"], edgecolor="white", width=0.5)
    ax.set_title("Target Distribution")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 10, str(v), ha="center", fontweight="bold")

    # (b) Feature correlation heatmap
    ax = axes[0, 1]
    corr = df[features + ["Potability"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax, linewidths=0.5, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Heatmap")

    # (c) Model accuracy comparison
    ax = axes[0, 2]
    names = list(results.keys())
    accs  = [results[n]["accuracy"] for n in names]
    colors = ["#3498db", "#9b59b6", "#e67e22", "#1abc9c"]
    bars = ax.barh(names, accs, color=colors, edgecolor="white")
    ax.set_xlim(0, 1)
    ax.set_title("Model Accuracy Comparison")
    ax.set_xlabel("Accuracy")
    for bar, v in zip(bars, accs):
        ax.text(v + 0.005, bar.get_y() + bar.get_height()/2,
                f"{v:.3f}", va="center", fontsize=9)

    # (d) Best model confusion matrix
    best_name = max(results, key=lambda n: results[n]["accuracy"])
    best      = results[best_name]
    ax = axes[1, 0]
    cm = confusion_matrix(y_test, best["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Unsafe", "Safe"],
                yticklabels=["Unsafe", "Safe"])
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    # (e) ROC curves
    ax = axes[1, 1]
    for name, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(y_test, results[name]["y_proba"])
        ax.plot(fpr, tpr, color=color, lw=1.5,
                label=f"{name} ({results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC Curves (AUC)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8)

    # (f) Feature importance (Random Forest)
    ax = axes[1, 2]
    rf = results["Random Forest"]["model"]
    importances = pd.Series(rf.feature_importances_, index=features).sort_values()
    importances.plot(kind="barh", ax=ax, color="#e67e22", edgecolor="white")
    ax.set_title("Feature Importance (Random Forest)")
    ax.set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig("water_quality_results.png", dpi=150, bbox_inches="tight")
    print("\n✅ Visualisation saved: water_quality_results.png")
    plt.show()


# ─────────────────────────────────────────────
# 5. PREDICT NEW SAMPLE
# ─────────────────────────────────────────────
def predict_sample(model, scaler_mean, scaler_std, features):
    """Predict potability for a single water sample."""
    print("\n" + "="*55)
    print("          PREDICT A WATER SAMPLE")
    print("="*55)
    # Example water sample
    sample = {
        "ph": 7.2, "Hardness": 180.0, "Solids": 15000.0,
        "Chloramines": 6.5, "Sulfate": 320.0, "Conductivity": 400.0,
        "Organic_carbon": 12.0, "Trihalomethanes": 55.0, "Turbidity": 3.5,
    }
    sample_df = pd.DataFrame([sample])[features]
    # Standardise manually using stored stats
    sample_scaled = (sample_df.values - scaler_mean) / scaler_std
    pred = model.predict(sample_scaled)[0]
    prob = model.predict_proba(sample_scaled)[0][1]
    label = "✅ SAFE TO DRINK" if pred == 1 else "❌ NOT SAFE"
    print(f"\nSample values: {sample}")
    print(f"\nPrediction: {label}")
    print(f"Confidence (safe probability): {prob:.2%}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load
    df = load_data("water_potability.csv")

    # 2. Explore
    explore_data(df)

    # 3. Preprocess
    X_train, X_test, y_train, y_test, features = preprocess(df)

    # 4. Train & evaluate
    results = train_models(X_train, X_test, y_train, y_test)

    # 5. Visualise
    visualise(df, results, features, y_test)

    # 6. Sample prediction (using best model)
    best_name = max(results, key=lambda n: results[n]["accuracy"])
    best_model = results[best_name]["model"]
    print(f"\n🏆 Best Model: {best_name} "
          f"(Accuracy: {results[best_name]['accuracy']:.4f})")

    # Refit scaler on training data for the predict function
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    sc.fit(X_train)
    predict_sample(best_model, sc.mean_, sc.scale_, features)

    print("\n✅ Project complete! Check water_quality_results.png for charts.")
