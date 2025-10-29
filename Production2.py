from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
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


# Define base models and parameter grids
def get_unfit_models_with_grids():
    models = []
    param_grids = []

    # Logistic Regression
    models.append(LogisticRegression(max_iter=1000))
    param_grids.append({
        'C': [0.01, 0.1, 1, 10],  # Regularization strength
        'solver': ['lbfgs', 'liblinear']
    })

    # Decision Tree
    models.append(DecisionTreeClassifier())
    param_grids.append({
        'max_depth': [3, 5, 7, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    })

    # AdaBoost
    models.append(AdaBoostClassifier())
    param_grids.append({
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 1.0]
    })

    # Random Forest
    models.append(RandomForestClassifier())
    param_grids.append({
        'n_estimators': [10, 50, 100],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5, 10]
    })

    return models, param_grids


# Fit base models with grid search
def fit_base_models_with_grid_search(X_train, y_train, X_test, models, param_grids):
    df_predictions = pd.DataFrame()
    best_models = []

    for i, (model, param_grid) in enumerate(zip(models, param_grids)):
        grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        predictions = best_model.predict(X_test)
        df_predictions[str(i)] = predictions
        best_models.append(best_model)
        print(f"Best parameters for {model.__class__.__name__}: {grid_search.best_params_}")
        print(f"Best CV accuracy for {model.__class__.__name__}: {grid_search.best_score_:.4f}")

    return df_predictions, best_models


# Fit stacked model with grid search
def fit_stacked_model_with_grid_search(X, y):
    stacked_model = LogisticRegression(max_iter=1000)
    param_grid = {
        'C': [0.01, 0.1, 1, 10],
        'solver': ['lbfgs', 'liblinear']
    }
    grid_search = GridSearchCV(stacked_model, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X, y)
    print(f"Best parameters for stacked LogisticRegression: {grid_search.best_params_}")
    print(f"Best CV accuracy for stacked LogisticRegression: {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_


# Train the models with grid search
unfit_models, param_grids = get_unfit_models_with_grids()
df_train_predictions, trained_base_models = fit_base_models_with_grid_search(X_train, y_train, X_train, unfit_models,
                                                                             param_grids)
stacked_model = fit_stacked_model_with_grid_search(df_train_predictions, y_train)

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
df_test_predictions, _ = fit_base_models_with_grid_search(X_train, y_train, X_test, trained_base_models, param_grids)
test_predictions = stacked_model.predict(df_test_predictions)

# Create submission file
submission = pd.DataFrame({
    'PassengerId': passenger_ids,
    'Survived': test_predictions
})
submission.to_csv('submission.csv', index=False)
print("Predictions saved to 'submission.csv'")
print(submission.head())