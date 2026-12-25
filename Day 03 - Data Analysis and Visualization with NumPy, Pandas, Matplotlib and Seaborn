# Company-Assigned AI Training Program
# Day 3 - NumPy, Pandas, Matplotlib and Seaborn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Exercise 1: Create and Reshape NumPy Array
print("\n--- Exercise 1: NumPy Array ---")

arr = np.arange(1, 21).reshape(4, 5)
print(arr)


# Exercise 2: Titanic Dataset Summary Statistics
print("\n--- Exercise 2: Titanic Dataset ---")

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

titanic = pd.read_csv(url)

print("\nFirst Five Records:")
print(titanic.head())

print("\nSummary Statistics:")
print(titanic.describe())


# Exercise 3: Product Sales Bar Chart
print("\n--- Exercise 3: Sales Bar Chart ---")

products = ["Product A", "Product B", "Product C", "Product D"]
sales = [120, 200, 150, 180]

plt.figure(figsize=(8, 5))
plt.bar(products, sales, color="skyblue")
plt.title("Sales of Four Products")
plt.xlabel("Products")
plt.ylabel("Sales")
plt.tight_layout()
plt.show()


# Exercise 4: Age vs Class Boxplot
print("\n--- Exercise 4: Titanic Boxplot ---")

plt.figure(figsize=(8, 5))
sns.boxplot(x="class", y="age", data=titanic)
plt.title("Age vs Class in Titanic Dataset")
plt.xlabel("Passenger Class")
plt.ylabel("Age")
plt.tight_layout()
plt.show()


# Exercise 5: Difference Between Pandas and NumPy
print("\n--- Exercise 5: Pandas vs NumPy ---")

print("NumPy helps me perform mathematical calculations using arrays.")

print("Pandas helps me organize, clean and analyze data using rows and columns.")

print("NumPy is useful for numerical computing, while Pandas is useful for working with datasets.")

print("\nDay 3 AI Training Completed Successfully!")
