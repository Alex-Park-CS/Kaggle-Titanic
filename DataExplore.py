from sklearn.preprocessing   import StandardScaler
import numpy  as np
import pandas as pd

# Load the data
data = pd.read_csv("train.csv")

# Drop irrelevant columns
data = data.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

# Step 2: Handle missing values
data['Age'] = data['Age'].fillna(data['Age'].median())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

# Step 3: Convert categorical variables
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})
data = pd.get_dummies(data, columns=['Embarked'], prefix='Embarked')

# Step 4: Feature engineering
data['FamilySize'] = data['SibSp'] + data['Parch'] + 1
data['IsAlone'] = (data['FamilySize'] == 1).astype(int)

# Step 5: Handle outliers (log transform Fare)
data['Fare'] = np.log1p(data['Fare'])  # log(1 + x) to handle zero fares

# Step 6: Normalize numerical columns
scaler = StandardScaler()
data[['Age', 'Fare']] = scaler.fit_transform(data[['Age', 'Fare']])

# Step 7: Split features and target
X = data.drop('Survived', axis=1)  # Features
y = data['Survived']               # Target

# Validation
print("Missing values:\n", X.isnull().sum())
print("\nFirst 5 rows of cleaned features:\n", X.head())
print("\nFirst 5 rows of target:\n", y.head())
print("\nSurvival distribution:\n", y.value_counts())

