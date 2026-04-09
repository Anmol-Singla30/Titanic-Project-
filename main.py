import pandas as pd
df = pd.read_csv("Titanic-Dataset.csv")
print(df.head())
print(df.info())

# df['Age'].fillna(df['Age'].mean(),inplace=True)
# df['Embarked'].fillna('S', inplace=True)

# df['Sex'] = df['Sex'].map({'male': 0, 'female':1})

# print(df['Survived'].value_counts())

# df['Family'] = df['SibSp'] + df['Parch']

# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression

# X = df[['Pclass', 'Sex', 'Age', 'Family']]
# y = df['Survived']

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# model = LogisticRegression()
# model.fit(X_train, y_train)

# from sklearn.metrics import accuracy_score

# y_pred = model.predict(X_test)
# print("Accuracy:", accuracy_score(y_test, y_pred))