import pandas as pd
df = pd.read_csv("Titanic-Dataset.csv")
print(df.head())
print(df.info())

df['Age'].fillna(df['Age'].median(),inplace=True)
df['Embarked'].fillna('S', inplace=True)

df['Sex'] = df['Sex'].map({'male': 0, 'female':1})

print(df.groupby('Sex')['Survived'].mean())

df['Family'] = df['SibSp'] + df['Parch']
df['IsAlone'] = (df['Family'] == 0).astype(int)

from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score, confusion_matrix

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))