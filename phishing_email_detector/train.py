"""Train, compare and evaluate phishing email models.

Usage:
    python train.py                       # uses data/emails.csv
    python train.py --data my_data.csv    # your own dataset
"""
import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import cross_val_score, train_test_split

from features import build_model

TEXT_COLS = ["text", "email text", "email_text", "body", "email", "message", "content"]
LABEL_COLS = ["label", "email type", "email_type", "class", "target", "type"]
PHISH_WORDS = {"phishing", "phishing email", "spam", "1", "malicious", "phish"}


def load_data(path):
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    text_col = next((cols[c] for c in TEXT_COLS if c in cols), None)
    label_col = next((cols[c] for c in LABEL_COLS if c in cols), None)
    if not text_col or not label_col:
        raise SystemExit(f"Could not find text/label columns. Columns are: {list(df.columns)}")
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "label"]
    df["y"] = df["label"].astype(str).str.lower().str.strip().isin(PHISH_WORDS).astype(int)
    return df["text"].astype(str), df["y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/emails.csv")
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit("Dataset not found. Run: python generate_sample_data.py")
    os.makedirs("outputs", exist_ok=True)

    X, y = load_data(args.data)
    print(f"Loaded {len(X)} emails  (Phishing: {y.sum()}, Safe: {(1 - y).sum()})")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    lines, best_name, best_acc, best_model = [], None, -1, None
    for name, clf in candidates.items():
        model = build_model(clf)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        cv = cross_val_score(build_model(clf), X_train, y_train, cv=5).mean()
        print(f"{name:<20} test accuracy = {acc:.4f}   5-fold CV = {cv:.4f}")
        lines.append(f"{name}: test accuracy={acc:.4f}, 5-fold CV={cv:.4f}")
        if acc > best_acc:
            best_name, best_acc, best_model = name, acc, model

    pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    report = classification_report(y_test, pred, target_names=["Safe", "Phishing"])

    print(f"\nBest model: {best_name}")
    print(f"Accuracy: {best_acc:.4f} ({best_acc * 100:.2f}%)")
    print("\nConfusion matrix (rows = real, columns = predicted):")
    print("                 Pred Safe   Pred Phishing")
    print(f"Real Safe        {cm[0][0]:>9}   {cm[0][1]:>13}")
    print(f"Real Phishing    {cm[1][0]:>9}   {cm[1][1]:>13}")
    print("\n" + report)

    ConfusionMatrixDisplay(cm, display_labels=["Safe", "Phishing"]).plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}\nAccuracy {best_acc * 100:.2f}%")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)

    joblib.dump(best_model, "outputs/phishing_model.joblib")
    with open("outputs/results.txt", "w") as f:
        f.write("\n".join(lines))
        f.write(f"\n\nBest model: {best_name}\nAccuracy: {best_acc:.4f}\n")
        f.write(f"\nConfusion matrix [[TN FP],[FN TP]]:\n{cm}\n\n{report}")
    print("Saved: outputs/phishing_model.joblib, outputs/confusion_matrix.png, outputs/results.txt")


if __name__ == "__main__":
    main()
