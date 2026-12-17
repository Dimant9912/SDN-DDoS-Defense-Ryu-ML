#Dimitris Antoniou Training Models for DDoS Detection 3.3 
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

FEATURE_NAMES = [
    'protocol',
    'pkt_len',
    'dst_port',
    'syn_flag',
    'tcp_window',
    'inter_arrival_time'
]

def load_processed_data():
    X_train = np.load("processed_data/X_train.npy")
    y_train = np.load("processed_data/y_train.npy")
    X_test = np.load("processed_data/X_test.npy")
    y_test = np.load("processed_data/y_test.npy")
    X_custom = np.load("processed_data/X_custom_val.npy")
    y_custom = np.load("processed_data/y_custom_val.npy")
    return X_train, y_train, X_test, y_test, X_custom, y_custom

def build_models():
    models = {
        "Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=12,
            min_samples_split=10,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            max_depth=15,
            min_samples_split=10,
            n_jobs=-1,
            random_state=42
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            metric="minkowski",
            p=2,
            n_jobs=-1
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, dual="auto", max_iter=3000, random_state=42),
            cv=3
        )
    }
    return models

def evaluate_dataset(model, X, y):
    start_time = time.perf_counter()
    y_pred = model.predict(X)
    end_time = time.perf_counter()

    total_ms = (end_time - start_time) * 1000.0
    per_sample_us = (total_ms / len(X)) * 1000.0
    y_prob = model.predict_proba(X)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y, y_pred) * 100.0,
        "Precision": precision_score(y, y_pred) * 100.0,
        "Recall": recall_score(y, y_pred) * 100.0,
        "F1-Score": f1_score(y, y_pred) * 100.0,
        "ROC-AUC": roc_auc_score(y, y_prob) * 100.0,
        "Total_Time_ms": total_ms,
        "Latency_us": per_sample_us,
        "CM": confusion_matrix(y, y_pred),
        "y_prob": y_prob
    }
    return metrics

if __name__ == "__main__":
    X_train, y_train, X_test, y_test, X_custom, y_custom = load_processed_data()
    models = build_models()
    os.makedirs("results", exist_ok=True)

    pub_results = {}
    sdn_results = {}

    for name, model in models.items():
        print(f"\n[*] Εκπαίδευση αλγορίθμου: {name}...")
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        res_pub = evaluate_dataset(model, X_test, y_test)
        res_sdn = evaluate_dataset(model, X_custom, y_custom)
        res_pub["Train_Time_s"] = train_sec

        pub_results[name] = res_pub
        sdn_results[name] = res_sdn

        print(f"    Χρόνος Εκπαίδευσης: {train_sec:.3f} s")
        print(f"    [Public Test] Acc: {res_pub['Accuracy']:.2f}% | Prec: {res_pub['Precision']:.2f}% | Rec: {res_pub['Recall']:.2f}% | F1: {res_pub['F1-Score']:.2f}% | AUC: {res_pub['ROC-AUC']:.2f}% | Latency: {res_pub['Latency_us']:.2f} us/pkt")
        print(f"    [SDN Custom]  Acc: {res_sdn['Accuracy']:.2f}% | Prec: {res_sdn['Precision']:.2f}% | Rec: {res_sdn['Recall']:.2f}% | F1: {res_sdn['F1-Score']:.2f}% | AUC: {res_sdn['ROC-AUC']:.2f}% | Latency: {res_sdn['Latency_us']:.2f} us/pkt")
        print(f"    Confusion Matrix (SDN Custom):\n{res_sdn['CM']}")

    # Αποθήκευση διαγραμμάτων ROC Curves
    plt.figure(figsize=(10, 6))
    for name, res in sdn_results.items():
        fpr, tpr, _ = roc_curve(y_custom, res["y_prob"])
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {res['ROC-AUC']:.2f}%)")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR / Recall)")
    plt.title("Σύγκριση Καμπυλών ROC στο Προσαρμοσμένο Σύνολο Δεδομένων SDN")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/roc_curves_sdn.png", dpi=300)
    plt.close()

    # Αποθήκευση διαγράμματος Feature Importance (από Random Forest)
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)
    plt.figure(figsize=(8, 5))
    plt.barh(range(len(indices)), importances[indices], color="#2b5c8f")
    plt.yticks(range(len(indices)), [FEATURE_NAMES[i] for i in indices])
    plt.xlabel("Σχετική Σπουδαιότητα Χαρακτηριστικού (Gini Importance)")
    plt.title("Σπουδαιότητα Χαρακτηριστικών στην Ανίχνευση Επιθέσεων DDoS")
    plt.tight_layout()
    plt.savefig("results/feature_importance.png", dpi=300)
    plt.close()

    # Αποθήκευση του Random Forest ως προεπιλεγμένου μοντέλου
    joblib.dump(rf_model, "processed_data/best_ddos_model.pkl")
    print("\n[+] Η εκπαίδευση ολοκληρώθηκε. Τα γραφήματα αποθηκεύτηκαν στον φάκελο results/.")