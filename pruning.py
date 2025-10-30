import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

titanic_data = sns.load_dataset('titanic')

titanic_data['sex'] = titanic_data['sex'].map({'male': 0, 'female': 1})

titanic_data['age'].fillna(titanic_data['age'].mean(), inplace=True)
titanic_data['embarked'].fillna(titanic_data['embarked'].mode()[0], inplace=True)

X = titanic_data[['pclass', 'sex', 'age', 'fare']]
y = titanic_data['survived']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(x_train, y_train)

y_pred = clf.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
print(f'Akurasi Model: {accuracy*100:.2f}%')

plt.figure(figsize=(12, 8))
plot_tree(
    clf, 
    feature_names=['pclass', 'sex', 'age', 'fare'], 
    class_names=['not survived', 'survived'], 
    filled=True
)
plt.show()