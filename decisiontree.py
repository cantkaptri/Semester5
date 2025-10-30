import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 1: Load & Preprocess Data 
data = sns.load_dataset('titanic')

data['sex'] = data['sex'].map({'male': 0, 'female': 1})
data['age'].fillna(data['age'].mean(), inplace=True)
data['embarked'].fillna(data['embarked'].mode()[0], inplace=True)

X = data[['pclass', 'sex', 'age', 'fare']]
y = data['survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 2: Model Tanpa Pruning 
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Akurasi Model (Tanpa Pruning): {accuracy * 100:.2f}%")

# Step 3: Model Dengan Pruning (Pre-Pruning) 
clf_pruned = DecisionTreeClassifier(max_depth=3, random_state=42)
clf_pruned.fit(X_train, y_train)
y_pred_pruned = clf_pruned.predict(X_test)
accuracy_pruned = accuracy_score(y_test, y_pred_pruned)
print(f"Akurasi Model (Dengan Pruning): {accuracy_pruned * 100:.2f}%")

# Step 4: Visualisasi Pohon Keputusan 
plt.figure(figsize=(12, 8))
plot_tree(clf, feature_names=['Pclass', 'Sex', 'Age', 'Fare'],
          class_names=['Not Survived', 'Survived'], filled=True)
plt.title("Pohon Keputusan Tanpa Pruning")
plt.show()

plt.figure(figsize=(12, 8))
plot_tree(clf_pruned, feature_names=['Pclass', 'Sex', 'Age', 'Fare'],
          class_names=['Not Survived', 'Survived'], filled=True)
plt.title("Pohon Keputusan Dengan Pruning (max_depth=3)")
plt.show()
