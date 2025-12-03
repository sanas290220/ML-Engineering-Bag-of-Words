import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.feature_extraction.text import CountVectorizer   # BoW di sini
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# =====================================================
# 1. Load dataset (VERSI GOOGLE COLAB)
# =====================================================
# Pastikan file 'combined_data.csv' sudah diupload ke Files Colab
file_path = "combined_data.csv"

if not os.path.exists(file_path):
    print("❌ ERROR: File 'combined_data.csv' tidak ditemukan!")
    print("👉 Silakan upload file dataset Anda ke menu 'Files' di sebelah kiri.")
else:
    df = pd.read_csv(file_path)

    # Pastikan kolom benar
    df = df[['label', 'text']].dropna()
    df['label'] = df['label'].astype(int)

    X = df['text']
    y = df['label']

    print("Jumlah data:", len(df))
    print("Distribusi label:")
    print(y.value_counts())

    # =====================================================
    # 2. Train-test split
    # =====================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # =====================================================
    # 3. Definisi model-model
    # =====================================================
    models = {
        "Multinomial NB": MultinomialNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "SVM": LinearSVC(random_state=42),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, n_jobs=-1, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    # untuk simpan hasil
    results = []

    # folder dasar (current directory di Colab)
    save_folder = "."

    # Folder khusus untuk confusion matrix BoW
    cm_bow_folder = os.path.join(save_folder, "cm_bow")
    os.makedirs(cm_bow_folder, exist_ok=True)

    # KFold untuk CV
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    # =====================================================
    # 4. Loop semua model
    # =====================================================
    for model_name, clf in models.items():
        print(f"\n==================== {model_name} (BoW) ====================")

        # Pipeline: BoW (CountVectorizer) + classifier
        pipe = Pipeline([
            ("bow", CountVectorizer(stop_words="english")),  # Perbedaan utama ada di sini (BoW)
            ("clf", clf)
        ])

        # ---------- Train & Test ----------
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

        print("Accuracy :", acc)
        print("Precision:", prec)
        print("Recall   :", rec)
        print("F1-score :", f1)

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        # ---------- Confusion Matrix ----------
        cm = confusion_matrix(y_test, y_pred)
        labels_names = ["Ham (0)", "Spam (1)"]

        plt.figure(figsize=(6, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels_names,
            yticklabels=labels_names
        )
        plt.title(f"Confusion Matrix (BoW + {model_name})")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")

        # nama file png disesuaikan model
        slug = model_name.lower().replace(" ", "_")
        cm_filename = os.path.join(cm_bow_folder, f"cm_bow_{slug}.png")
        plt.savefig(cm_filename, dpi=300, bbox_inches="tight")
        
        # Tampilkan plot di output Colab
        plt.show()
        plt.close()

        print(f"Confusion matrix saved as: {cm_filename}")

        # ---------- Cross Validation ----------
        cv_scores = cross_val_score(
            pipe, X, y,
            cv=kfold,
            scoring="accuracy"
        )
        mean_cv = cv_scores.mean()
        std_cv = cv_scores.std()

        print("CV Accuracies:", cv_scores)
        print("Mean CV Acc :", mean_cv)
        print("Std CV Acc  :", std_cv)

        # simpan ke list hasil
        results.append({
            "Model": model_name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
            "Mean CV Acc": mean_cv,
            "Std CV": std_cv
        })

    # =====================================================
    # 5. Buat tabel hasil (DataFrame)
    # =====================================================
    results_df = pd.DataFrame(results)

    order = ["Multinomial NB", "Random Forest", "SVM", "Logistic Regression", "Decision Tree"]
    # Filter order agar hanya yang ada di results (handling error case)
    results_df["order"] = results_df["Model"].apply(lambda x: order.index(x) if x in order else 99)
    results_df = results_df.sort_values("order").drop(columns="order")

    print("\n\n=== TABEL PERBANDINGAN MODEL (BoW) ===")
    print(results_df.to_string(index=False))

    print("\n=== TABEL FORMAT MARKDOWN (BoW) ===")
    print(results_df.to_markdown(index=False, floatfmt=".4f"))

    # =====================================================
    # 6. Grafik perbandingan Mean CV Accuracy
    # =====================================================
    plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df["Mean CV Acc"], color='salmon') # Warna beda dikit biar variasi
    plt.ylim(0, 1.1)
    plt.ylabel("Mean CV Accuracy")
    plt.title("Perbandingan Mean CV Accuracy antar Model (BoW)")
    plt.xticks(rotation=30, ha="right")

    acc_plot_path = os.path.join(save_folder, "mean_cv_accuracy_bow_comparison.png")
    plt.tight_layout()
    plt.savefig(acc_plot_path, dpi=300, bbox_inches="tight")
    
    # Tampilkan plot
    plt.show()
    plt.close()

    print(f"\nGrafik Mean CV Accuracy (BoW) saved as: {acc_plot_path}")