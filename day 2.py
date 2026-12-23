# Company-Assigned AI Training Program
# Python Chatbot and Mini Exercises

# 1. Simple AI Chatbot
print("\n--- AI Chatbot ---")

name = "Alex"
age = 25

if age < 18:
    print(f"Hello {name}, you are a young AI learner!")
elif 18 <= age < 30:
    print(f"Hello {name}, you are an aspiring AI professional!")
else:
    print(f"Hello {name}, AI has no age limit!")


# Exercise 1: Even or Odd Number
print("\n--- Exercise 1: Even or Odd ---")

import sys
input_line = sys.stdin.readline().strip()
num = int(input_line) if input_line else 7


if num % 2 == 0:
    print(num, "is an even number")
else:
    print(num, "is an odd number")


# Exercise 2: Student Marks Dictionary
print("\n--- Exercise 2: Student Marks ---")

students = {
    "Rahul": 85,
    "Priya": 45,
    "Arjun": 70,
    "Sneha": 90,
    "Kiran": 35
}

print("Students who passed:")

for name, marks in students.items():
    if marks >= 50:
        print(name, "-", marks)


# Exercise 3: First 10 Multiples of 5
print("\n--- Exercise 3: Multiples of 5 ---")

for i in range(1, 11):
    print(5 * i)


# Exercise 4: Arithmetic Function
print("\n--- Exercise 4: Arithmetic Function ---")

def calculate(a, b):
    return a + b, a - b, a * b

a = 12
b = 4

total, difference, product = calculate(a, b)

print("Sum:", total)
print("Difference:", difference)
print("Product:", product)


# Exercise 5: Skip Multiples of 3
print("\n--- Exercise 5: Skip Multiples of 3 ---")

i = 1

while i <= 20:
    if i % 3 != 0:
        print(i, end=" ")
    i += 1

print("\n\nAll exercises completed successfully!")
