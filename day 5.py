# Company-Assigned AI Training Program
# Day 5 - Linear and Logistic Regression

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# PART 6: TITANIC SURVIVAL PREDICTION

print("\n--- Titanic Survival Prediction ---")

if os.path.exists("titanic.csv"):
    titanic = pd.read_csv("titanic.csv")
else:
    print("Using an embedded sample dataset (no network required).")
    titanic = pd.DataFrame({
        "age": [22, 38, 26, 35, 28, 2, 54, 27, 14, 4, 58, 20,
                39, 31, 19, 40, 30, 16, 45, 25, 33, 6, 50, 21],
        "sex": ["male", "female", "female", "female", "male", "female",
                "male", "female", "female", "female", "male", "male",
                "female", "female", "male", "female", "male", "female",
                "female", "male", "female", "female", "male", "male"],
        "fare": [7.25, 71.28, 7.93, 53.10, 8.05, 21.08, 51.86, 11.13,
                 30.07, 16.70, 26.55, 8.05, 13.00, 26.00, 7.90, 83.48,
                 7.90, 12.29, 52.00, 10.50, 26.00, 12.48, 30.00, 7.75],
        "class": ["Third", "First", "Third", "First", "Second", "Third",
                  "First", "Second", "Third", "Third", "First", "Third",
                  "Second", "Second", "Third", "First", "Third", "Third",
                  "First", "Second", "First", "Third", "Second", "Third"],
        "survived": [0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0,
                     1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0]
    })


print(titanic.head())

# Select features and target
X = titanic[["age", "sex", "fare", "class"]]
y = titanic["survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

# Handle missing values and encode categories
preprocess = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"),
     ["age", "fare"]),

    ("category", Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), ["sex", "class"])
])

# Train Logistic Regression model
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", round(accuracy * 100, 2), "%")

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Predict survival of a new passenger
# Assumed ticket fare: 10

passenger = pd.DataFrame({
    "age": [30],
    "sex": ["male"],
    "fare": [10],
    "class": ["Third"]
})

result = model.predict(passenger)
probability = model.predict_proba(passenger)[0][1]

print("\nPassenger Age: 30")
print("Gender: Male")
print("Class: Third")
print("Assumed Fare: 10")

if result[0] == 1:
    print("Prediction: Survived")
else:
    print("Prediction: Did Not Survive")

print("Survival Probability:",
      round(probability * 100, 2), "%")


# PART 7: MINI EXERCISES

# Exercise 1: House Size vs Price

print("\n--- House Price Prediction ---")

house = pd.DataFrame({
    "Size": [500, 1000, 1500, 2000, 2500, 3000],
    "Price": [1500000, 3000000, 4500000,
              6000000, 7500000, 9000000]
})

X = house[["Size"]]
y = house["Price"]

house_model = LinearRegression()
house_model.fit(X, y)

new_house = pd.DataFrame({
    "Size": [1800]
})

price = house_model.predict(new_house)

print("House Size: 1800 sq.ft")
print("Predicted Price:", round(price[0], 2))


# Exercise 2: Student Pass Prediction

print("\n--- Student Pass Prediction ---")

students = pd.DataFrame({
    "StudyHours": [1, 2, 2, 3, 3, 4, 4,
                   5, 5, 6, 6, 7, 8, 9, 10],

    "Attendance": [35, 40, 45, 50, 55,
                   60, 65, 70, 75, 80,
                   85, 90, 92, 95, 98],

    "Pass": [0, 0, 0, 0, 0, 0, 1,
             1, 1, 1, 1, 1, 1, 1, 1]
})

X = students[["StudyHours", "Attendance"]]
y = students["Pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42,
    stratify=y
)

student_model = LogisticRegression(max_iter=1000)

student_model.fit(X_train, y_train)

new_student = pd.DataFrame({
    "StudyHours": [6],
    "Attendance": [85]
})

student_result = student_model.predict(new_student)

print("Study Hours: 6")
print("Attendance: 85%")

if student_result[0] == 1:
    print("Prediction: Pass")
else:
    print("Prediction: Fail")


# Exercise 3: Plot Sigmoid Curve

print("\n--- Sigmoid Curve ---")

x = np.linspace(-10, 10, 100)

sigmoid = 1 / (1 + np.exp(-x))

plt.figure(figsize=(8, 5))
plt.plot(x, sigmoid, color="blue")
plt.title("Sigmoid Function")
plt.xlabel("Input")
plt.ylabel("Probability")
plt.grid(True)
plt.tight_layout()
plt.show()


# Exercise 4: Confusion Matrix

print("\n--- Student Model Evaluation ---")

student_predictions = student_model.predict(X_test)

print("Accuracy:",
      round(accuracy_score(
          y_test, student_predictions
      ) * 100, 2), "%")

print("Confusion Matrix:")

print(confusion_matrix(
    y_test, student_predictions,
    labels=[0, 1]
))


# Exercise 5: Linear vs Logistic Regression

print("\n--- Linear vs Logistic Regression ---")

print("Linear Regression predicts numerical values.")

print("Example: House price and employee salary.")

print("Logistic Regression predicts categories.")

print("Example: Student pass or fail and survival.")

print("Linear Regression produces continuous values.")

print("Logistic Regression uses probabilities to predict classes.")

print("\nDay 5 AI Training Completed Successfully!")
