from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

y_pred_before = clf.predict(X_test)
accuracy_before = accuracy_score(y_test, y_pred_before)
print(f"Akurasi Sebelum Pruning: {accuracy_before*100:.2f}%")

plt.figure(figsize=(12, 8))
plot_tree(
    clf, 
    filled=True, 
    feature_names=iris.feature_names, 
    class_names=iris.target_names
)
plt.title("Decision Tree Sebelum Pruning")
plt.show()

path = clf.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas

train_scores = []
test_scores = []

for alpha in ccp_alphas:
    clf_temp = DecisionTreeClassifier(random_state=42, ccp_alpha=alpha)
    clf_temp.fit(X_train, y_train)
    train_scores.append(clf_temp.score(X_train, y_train))
    test_scores.append(clf_temp.score(X_test, y_test))

plt.figure(figsize=(8, 5))
plt.plot(ccp_alphas, train_scores, marker='o', label='Training Accuracy')
plt.plot(ccp_alphas, test_scores, marker='o', label='Testing Accuracy')
plt.xlabel("ccp_alpha (nilai pruning)")
plt.ylabel("Akurasi")
plt.legend()
plt.title("Perbandingan Akurasi Training vs Testing terhadap Alpha")
plt.show()

optimal_alpha = ccp_alphas[test_scores.index(max(test_scores))]
print(f"Alpha Optimal: {optimal_alpha:.5f}")

clf_pruned_manual = DecisionTreeClassifier(random_state=42, ccp_alpha=0.02)
clf_pruned_manual.fit(X_train, y_train)

print("Akurasi Setelah Pruning Manual:", clf_pruned_manual.score(X_test, y_test) * 100, "%")

plt.figure(figsize=(10, 6))
plot_tree(
    clf_pruned_manual, 
    filled=True,
    feature_names=iris.feature_names,
    class_names=iris.target_names
)
plt.title("Decision Tree Setelah Pruning Manual (alpha=0.02)")
plt.show()