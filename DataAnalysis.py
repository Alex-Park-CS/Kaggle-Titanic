import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the training data
train_data = pd.read_csv("train.csv")

# Set the style for better visuals
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# 1. Survival Distribution (Bar Plot)
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=train_data)
plt.title('Survival Distribution (0 = No, 1 = Yes)')
plt.xlabel('Survived')
plt.ylabel('Count')
plt.xticks([0, 1], ['No', 'Yes'])
plt.show()

# 2. Survival by Pclass (Stacked Bar Plot)
plt.figure(figsize=(8, 5))
pclass_survival = pd.crosstab(train_data['Pclass'], train_data['Survived'])
pclass_survival.plot(kind='bar', stacked=True, color=['red', 'green'])
plt.title('Survival by Passenger Class')
plt.xlabel('Pclass (1 = 1st, 2 = 2nd, 3 = 3rd)')
plt.ylabel('Count')
plt.legend(['Did Not Survive', 'Survived'])
plt.show()

# 3. Survival by Sex (Stacked Bar Plot)
plt.figure(figsize=(8, 5))
sex_survival = pd.crosstab(train_data['Sex'], train_data['Survived'])
sex_survival.plot(kind='bar', stacked=True, color=['red', 'green'])
plt.title('Survival by Sex')
plt.xlabel('Sex')
plt.ylabel('Count')
plt.legend(['Did Not Survive', 'Survived'])
plt.show()

# 4. Age Distribution by Survival (Histogram)
plt.figure(figsize=(10, 6))
sns.histplot(data=train_data, x='Age', hue='Survived', multiple='stack', bins=30, palette=['red', 'green'])
plt.title('Age Distribution by Survival')
plt.xlabel('Age')
plt.ylabel('Count')
plt.legend(['Did Not Survive', 'Survived'])
plt.show()

# 5. Fare Distribution by Survival (Box Plot)
plt.figure(figsize=(8, 5))
sns.boxplot(x='Survived', y='Fare', data=train_data, palette=['red', 'green'])
plt.title('Fare Distribution by Survival')
plt.xlabel('Survived')
plt.ylabel('Fare')
plt.xticks([0, 1], ['No', 'Yes'])
plt.show()

# 6. Correlation Heatmap of Numerical Features
plt.figure(figsize=(10, 8))
numerical_cols = ['Age', 'SibSp', 'Parch', 'Fare', 'Survived']
corr_matrix = train_data[numerical_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, center=0)
plt.title('Correlation Heatmap of Numerical Features')
plt.show()

# 7. Survival by Embarked (Stacked Bar Plot)
plt.figure(figsize=(8, 5))
embarked_survival = pd.crosstab(train_data['Embarked'], train_data['Survived'])
embarked_survival.plot(kind='bar', stacked=True, color=['red', 'green'])
plt.title('Survival by Port of Embarkation')
plt.xlabel('Embarked (C = Cherbourg, Q = Queenstown, S = Southampton)')
plt.ylabel('Count')
plt.legend(['Did Not Survive', 'Survived'])
plt.show()

# Additional: Missing Values
plt.figure(figsize=(8, 5))
sns.heatmap(train_data.isnull(), cbar=False, cmap='viridis')
plt.title('Missing Values Heatmap')
plt.show()