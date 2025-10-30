# ===============================================
# 🌸 Decision Tree dengan Post-Pruning (Dataset Iris)
# ===============================================

# === Import Library ===
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import pandas as pd

# === Langkah 1: Load Dataset ===
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# Split data menjadi train dan test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Langkah 2: Model Decision Tree Tanpa Pruning ===
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Prediksi dan hitung akurasi
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Akurasi Model (Tanpa Pruning): {accuracy * 100:.2f}%")

# === Langkah 3: Post-Pruning dengan Cost Complexity Pruning ===
# Cari nilai alpha (ccp_alpha) optimal
path = clf.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas

models = []
for ccp in ccp_alphas:
    model = DecisionTreeClassifier(random_state=42, ccp_alpha=ccp)
    model.fit(X_train, y_train)
    models.append(model)

# Evaluasi akurasi tiap alpha
train_acc = [accuracy_score(y_train, m.predict(X_train)) for m in models]
test_acc = [accuracy_score(y_test, m.predict(X_test)) for m in models]

# Visualisasi pengaruh alpha terhadap akurasi
plt.figure(figsize=(8,5))
plt.plot(ccp_alphas, train_acc, marker='o', label='Train Accuracy')
plt.plot(ccp_alphas, test_acc, marker='o', label='Test Accuracy')
plt.xlabel('ccp_alpha (nilai pruning)')
plt.ylabel('Akurasi')
plt.legend()
plt.title('Perbandingan Akurasi Train vs Test pada Berbagai Nilai Alpha')
plt.show()

# === Langkah 4: Model dengan Alpha Optimal (misal 0.01) ===
clf_pruned = DecisionTreeClassifier(random_state=42, ccp_alpha=0.01)
clf_pruned.fit(X_train, y_train)

# Prediksi ulang setelah pruning
y_pred_pruned = clf_pruned.predict(X_test)
accuracy_pruned = accuracy_score(y_test, y_pred_pruned)
print(f"Akurasi Model (Dengan Post-Pruning): {accuracy_pruned * 100:.2f}%")

# === Langkah 5: Visualisasi Pohon Keputusan ===
plt.figure(figsize=(12,8))
plot_tree(clf, feature_names=iris.feature_names,
          class_names=iris.target_names, filled=True)
plt.title("🌳 Pohon Keputusan Sebelum Pruning")
plt.show()

plt.figure(figsize=(12,8))
plot_tree(clf_pruned, feature_names=iris.feature_names,
          class_names=iris.target_names, filled=True)
plt.title("🌿 Pohon Keputusan Setelah Post-Pruning (ccp_alpha=0.01)")
plt.show()

# === Kesimpulan Otomatis ===
print("\n=== Kesimpulan ===")
if accuracy_pruned <= accuracy:
    print(f"Setelah post-pruning, akurasi sedikit turun dari {accuracy*100:.2f}% ke {accuracy_pruned*100:.2f}%,")
    print("namun model menjadi lebih sederhana dan memiliki generalisasi yang lebih baik (tidak overfitting).")
else:
    print(f"Akurasi meningkat setelah pruning dari {accuracy*100:.2f}% ke {accuracy_pruned*100:.2f}% — model lebih efisien!")
