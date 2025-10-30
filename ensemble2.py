

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv(r"diabetes.csv")  
print("Dataset shape:", df.shape)
print(df.head())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_lr = LogisticRegression(max_iter=1000, random_state=42)
model_dt = DecisionTreeClassifier(random_state=42)
model_ab = AdaBoostClassifier(random_state=42)

model_lr.fit(X_train_scaled, y_train)
model_dt.fit(X_train, y_train)
model_ab.fit(X_train_scaled, y_train)

y_pred_lr = model_lr.predict(X_test_scaled)
y_pred_dt = model_dt.predict(X_test)
y_pred_ab = model_ab.predict(X_test_scaled)

acc_lr = accuracy_score(y_test, y_pred_lr)
acc_dt = accuracy_score(y_test, y_pred_dt)
acc_ab = accuracy_score(y_test, y_pred_ab)

# 8. Cetak akurasi
print("\n=== Akurasi Model ===")
print(f"Logistic Regression : {acc_lr:.4f}")
print(f"Decision Tree        : {acc_dt:.4f}")
print(f"AdaBoost             : {acc_ab:.4f}")

# =======================================================
# VISUALISASI
# =======================================================

# 9. Bar chart perbandingan akurasi
models = ['Logistic Regression', 'Decision Tree', 'AdaBoost']
accuracies = [acc_lr, acc_dt, acc_ab]

plt.figure(figsize=(7,5))
plt.bar(models, accuracies, color=['skyblue','lightgreen','salmon'])
plt.title("Perbandingan Akurasi Model")
plt.ylabel("Akurasi")
plt.ylim(0,1)
for i, acc in enumerate(accuracies):
    plt.text(i, acc + 0.01, f"{acc:.2f}", ha='center', fontsize=11)
plt.show()

# 10. Confusion Matrix untuk setiap model
for name, model, X_t in [
    ("Logistic Regression", model_lr, X_test_scaled),
    ("Decision Tree", model_dt, X_test),
    ("AdaBoost", model_ab, X_test_scaled)
]:
    cm = confusion_matrix(y_test, model.predict(X_t))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.show()

# 11. ROC Curve & AUC
plt.figure(figsize=(7,6))

for name, model, X_t in [
    ("Logistic Regression", model_lr, X_test_scaled),
    ("Decision Tree", model_dt, X_test),
    ("AdaBoost", model_ab, X_test_scaled)
]:
    y_prob = model.predict_proba(X_t)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")

plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()