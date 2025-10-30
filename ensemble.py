import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

iris = sns.load_dataset('iris')

print("Menampilkan pairplot untuk dataset Iris...")
sns.pairplot(iris, hue='species')
plt.show()

titanic = sns.load_dataset('titanic')

print("Menampilkan countplot untuk dataset Titanic...")
sns.countplot(x='class', hue='survived', data=titanic)
plt.show()

X_iris = iris.drop('species', axis=1)
y_iris = iris['species']
X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(X_iris, y_iris, test_size=0.2, random_state=42)


titanic.dropna(inplace=True, subset=['age', 'fare'])
X_titanic = titanic.drop(['survived', 'embark_town', 'who', 'adult_male', 'alive', 'deck', 'embarked'], axis=1)
y_titanic = titanic['survived']
X_titanic = pd.get_dummies(X_titanic, drop_first=True) 
X_train_titanic, X_test_titanic, y_train_titanic, y_test_titanic = train_test_split(X_titanic, y_titanic, test_size=0.2, random_state=42)

# ===================================================================
# 3. Implementasi Random Forest (Bagging) pada Dataset Iris (dari download.png)
# ===================================================================

# Bangun model Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_iris, y_train_iris)

# Prediksi hasil
y_pred_iris = rf.predict(X_test_iris)

# Evaluasi akurasi
accuracy_rf = accuracy_score(y_test_iris, y_pred_iris)
print(f'Akurasi Random Forest pada dataset Iris: {accuracy_rf}')

# ===================================================================
# 4. Implementasi AdaBoost (Boosting) pada Dataset Titanic (dari download.png)
# ===================================================================

# Bangun model AdaBoost
ada = AdaBoostClassifier(n_estimators=50, random_state=42)
ada.fit(X_train_titanic, y_train_titanic)

# Prediksi hasil
y_pred_titanic = ada.predict(X_test_titanic)

# Evaluasi akurasi
accuracy_ada = accuracy_score(y_test_titanic, y_pred_titanic)
print(f'Akurasi AdaBoost pada dataset Titanic: {accuracy_ada}')

# ===================================================================
# 5. Visualisasi Hasil dengan Seaborn (dari download (1).png)
# ===================================================================

# Confusion matrix untuk Random Forest (Iris dataset)
cm_rf = confusion_matrix(y_test_iris, y_pred_iris)

# Visualisasi confusion matrix Random Forest
print("Menampilkan Confusion Matrix untuk Random Forest (Iris)...")
plt.figure(figsize=(6, 4))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', xticklabels=iris['species'].unique(), yticklabels=iris['species'].unique())
plt.title('Confusion Matrix Random Forest (Iris)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Confusion matrix untuk AdaBoost (Titanic dataset)
cm_ada = confusion_matrix(y_test_titanic, y_pred_titanic)

# Visualisasi confusion matrix AdaBoost
print("Menampilkan Confusion Matrix untuk AdaBoost (Titanic)...")
plt.figure(figsize=(6, 4))
sns.heatmap(cm_ada, annot=True, fmt='d', cmap='Blues', xticklabels=['Did not Survive', 'Survived'], yticklabels=['Did not Survive', 'Survived'])
plt.title('Confusion Matrix AdaBoost (Titanic)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("Eksekusi skrip selesai.")