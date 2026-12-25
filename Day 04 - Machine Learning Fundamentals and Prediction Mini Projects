# Company-Assigned AI Training Program
# Day 4 - Machine Learning Fundamentals

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline


# PART 7: HOUSE PRICE PREDICTION

print("\n--- House Price Prediction ---")

try:
    house = pd.read_csv("house.csv")

except FileNotFoundError:
    house = pd.DataFrame({
        "Size": [800, 1000, 1200, 1400, 1600,
                 1800, 2000, 2200, 2400, 2600],
        "Bedrooms": [1, 2, 2, 3, 3, 3, 4, 4, 4, 5],
        "Location": ["Urban", "Rural", "Urban",
                     "Rural", "Urban", "Rural",
                     "Urban", "Rural", "Urban", "Rural"],
        "Price": [2500000, 2800000, 3500000,
                  3800000, 4500000, 4800000,
                  5500000, 5800000, 6500000, 7000000]
    })

    print("Using sample house dataset.")

# Remove missing target values
house = house.dropna(subset=["Price"])

X = house[["Size", "Bedrooms", "Location"]]
y = house["Price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fill missing values and encode Location
preprocess = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"),
     ["Size", "Bedrooms"]),

    ("category", Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), ["Location"])
])

# Train Linear Regression model
model = Pipeline([
    ("preprocess", preprocess),
    ("regression", LinearRegression())
])

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

# Predict new house price
new_house = pd.DataFrame({
    "Size": [1500],
    "Bedrooms": [3],
    "Location": ["Urban"]
})

price = model.predict(new_house)

print("Predicted House Price:", round(price[0], 2))


# PART 8: TITANIC SURVIVAL PREDICTION

print("\n--- Titanic Survival Prediction ---")

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

titanic = pd.read_csv(url)

X = titanic[["age", "sex", "fare", "class"]]
y = titanic["survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

# Fill missing values and encode categories
preprocess = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"),
     ["age", "fare"]),

    ("category", Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), ["sex", "class"])
])

# Logistic Regression
logistic = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=1000))
])

logistic.fit(X_train, y_train)

logistic_pred = logistic.predict(X_test)
logistic_acc = accuracy_score(y_test, logistic_pred)

# Decision Tree
tree = Pipeline([
    ("preprocess", preprocess),
    ("model", DecisionTreeClassifier(
        max_depth=5, random_state=42
    ))
])

tree.fit(X_train, y_train)

tree_pred = tree.predict(X_test)
tree_acc = accuracy_score(y_test, tree_pred)

print("Logistic Regression Accuracy:",
      round(logistic_acc * 100, 2), "%")

print("Decision Tree Accuracy:",
      round(tree_acc * 100, 2), "%")

# Compare models
if logistic_acc > tree_acc:
    print("Logistic Regression performs better.")
elif tree_acc > logistic_acc:
    print("Decision Tree performs better.")
else:
    print("Both models have equal accuracy.")


# PART 9: MINI EXERCISES

# Exercise 1: Supervised Learning

print("\n--- Supervised Learning Examples ---")

print("1. House price prediction")
print("2. Email spam detection")
print("3. Employee salary prediction")


# Exercise 2: Unsupervised Learning

print("\n--- Unsupervised Learning Examples ---")

print("1. Customer segmentation")
print("2. Grouping similar news articles")


# Exercise 3: Salary vs Experience

print("\n--- Salary Prediction ---")

salary_data = pd.DataFrame({
    "Experience": [1, 2, 3, 4, 5, 6],
    "Salary": [25000, 30000, 35000,
               40000, 45000, 50000]
})

X = salary_data[["Experience"]]
y = salary_data["Salary"]

salary_model = LinearRegression()
salary_model.fit(X, y)

new_experience = pd.DataFrame({
    "Experience": [7]
})

salary = salary_model.predict(new_experience)

print("Experience: 7 years")
print("Predicted Salary:", round(salary[0], 2))


# Exercise 4: Reinforcement Learning

print("\n--- Reinforcement Learning ---")

print("A robot learns to navigate a warehouse.")
print("It receives rewards for reaching its destination.")
print("It receives penalties for hitting obstacles.")
print("Over time, it learns better navigation strategies.")


# Exercise 5: ML Workflow

print("\n--- Machine Learning Workflow ---")

print("Data Collection")
print("      |")
print("Data Preprocessing")
print("      |")
print("Train/Test Split")
print("      |")
print("Model Training")
print("      |")
print("Model Evaluation")
print("      |")
print("Prediction and Deployment")

print("\nDay 4 AI Training Completed Successfully!")
