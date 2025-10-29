from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd

# Load training data
train_data = pd.read_csv("train.csv")


# Preprocess training data
def preprocess_data(df, scaler=None, is_train=True):
    # Drop irrelevant columns
    df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1, errors='ignore')

    # Handle missing values
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())  # For test data

    # Convert categorical variables
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked')

    # Feature engineering
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # Handle outliers (log transform Fare)
    df['Fare'] = np.log1p(df['Fare'])

    # Normalize numerical columns
    if is_train:
        scaler = StandardScaler()
        df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])
    else:
        df[['Age', 'Fare']] = scaler.transform(df[['Age', 'Fare']])

    return df, scaler


# Preprocess training data
train_data_processed, scaler = preprocess_data(train_data)
X_train = train_data_processed.drop('Survived', axis=1)
y_train = train_data_processed['Survived']


# Define base models
def get_unfit_models():
    models = list()
    models.append(LogisticRegression(max_iter=1000))
    models.append(DecisionTreeClassifier())
    models.append(AdaBoostClassifier())
    models.append(RandomForestClassifier(n_estimators=10))
    return models


# Fit base models and get predictions
def fit_base_models(X_train, y_train, X_test, models):
    df_predictions = pd.DataFrame()
    for i, model in enumerate(models):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        df_predictions[str(i)] = predictions
    return df_predictions, models


# Fit stacked model
def fit_stacked_model(X, y):
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model


# Create models and fit them
unfit_models = get_unfit_models()
df_train_predictions, trained_base_models = fit_base_models(X_train, y_train, X_train, unfit_models)
stacked_model = fit_stacked_model(df_train_predictions, y_train)

# Load and preprocess test data
test_data = pd.read_csv("test.csv")
passenger_ids = test_data['PassengerId']
test_data_processed, _ = preprocess_data(test_data, scaler=scaler, is_train=False)
X_test = test_data_processed

# Ensure test data has the same columns as training data
missing_cols = set(X_train.columns) - set(X_test.columns)
for col in missing_cols:
    X_test[col] = 0
X_test = X_test[X_train.columns]  # Reorder columns to match training data

# Make predictions on test data
df_test_predictions, _ = fit_base_models(X_train, y_train, X_test, trained_base_models)
test_predictions = stacked_model.predict(df_test_predictions)

# Create submission file
submission = pd.DataFrame({
    'PassengerId': passenger_ids,
    'Survived': test_predictions
})
submission.to_csv('submission.csv', index=False)
print("Predictions saved to 'submission.csv'")
print(submission.head())