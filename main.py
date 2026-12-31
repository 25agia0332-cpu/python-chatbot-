import os
import random

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# 1. Load dataset or generate sample data if the file is missing
if os.path.isfile("mall_customers.csv"):
    df = pd.read_csv("mall_customers.csv")
else:
    print("mall_customers.csv not found; using synthetic sample data.")
    rng = random.Random(42)
    centers = [(25, 25, 75), (45, 80, 20), (33, 80, 80),
               (48, 25, 20), (38, 50, 50)]
    rows = []
    for age, income, spending in centers:
        for _ in range(40):
            rows.append({
                "Age": max(18, min(80, round(rng.gauss(age, 5)))),
                "Income": max(1, round(rng.gauss(income, 8), 1)),
                "Spending Score": max(1, min(100, round(rng.gauss(spending, 8))))
            })
    df = pd.DataFrame(rows)

# Select features and handle missing values
df = df[["Age", "Income", "Spending Score"]].dropna()
X = StandardScaler().fit_transform(df)

# 2. Elbow Method
sse = []

for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    sse.append(km.inertia_)

plt.plot(range(1, 11), sse, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("SSE")
plt.show()

# 3. K-Means Clustering
k = 5  # Adjust according to elbow graph
km = KMeans(n_clusters=k, random_state=42, n_init=10)
df["KMeans"] = km.fit_predict(X)

# 4. Hierarchical Clustering
dendrogram(linkage(X, method="ward"))
plt.title("Dendrogram")
plt.show()

hc = AgglomerativeClustering(n_clusters=k)
df["Hierarchical"] = hc.fit_predict(X)

# 5. DBSCAN Clustering
db = DBSCAN(eps=0.5, min_samples=5)
df["DBSCAN"] = db.fit_predict(X)

print("Outliers:", (df["DBSCAN"] == -1).sum())

# 6. Visualization and Model Evaluation
for model in ["KMeans", "Hierarchical", "DBSCAN"]:

    plt.scatter(df["Income"], df["Spending Score"],
                c=df[model], cmap="rainbow")

    plt.title(model)
    plt.xlabel("Income")
    plt.ylabel("Spending Score")
    plt.show()

    mask = df[model] != -1
    labels = df.loc[mask, model]

    if 2 <= labels.nunique() < len(labels):
        score = silhouette_score(X[mask], labels)
        print(model, "Silhouette Score:", round(score, 3))
    else:
        print(model, "Score unavailable")

# 7. Save results
df.to_csv("customer_results.csv", index=False)

print(df.head())
print("Project Completed Successfully!")
