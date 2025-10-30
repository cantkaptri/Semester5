import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

file_path = 'PlayTennisData.csv'  
df = pd.read_csv(file_path)

print("Data Awal:")
print(df.head())

le = LabelEncoder()
for column in df.select_dtypes(include=['object']).columns:
    df[column] = le.fit_transform(df[column])

print("\nData Setelah Label Encoding:")
print(df.head())

X = df.drop(columns=['Play'])   
y = df['Play']                 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("\nHasil Prediksi:", y_pred)

results = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})
print("\nActual vs Predicted:")
print(results)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(12,8))
plot_tree(
    clf,
    feature_names=X.columns,
    class_names=['0','1'],
    filled=True,
    rounded=True
)
plt.title("Decision Tree - PlayTennis Example")
plt.show()
