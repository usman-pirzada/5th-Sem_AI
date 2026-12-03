# --- K-Means Clustering (Unsupervised — Customer Income & Spending) ---

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Direct in-code data (NO target y column — Unsupervised!)
data = {
    'income':   [15, 16, 18, 20, 48, 50, 52, 55, 85, 88, 90, 95],
    'spending': [80, 82, 78, 85, 45, 50, 48, 52, 15, 18, 20, 12]
}
df = pd.DataFrame(data)

# 1. MANDATORY: Scale features before K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# 2. Elbow Method (WCSS) to check K = 1..6
wcss = []
for k in range(1, 7):
    km = KMeans(n_clusters=k, init='k-means++', random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)
print("WCSS (k=1..6):", [round(w, 2) for w in wcss])

# 3. Train final K-Means with K=3
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(X_scaled)
df['Cluster'] = clusters

print(df)
print("Silhouette Score:", silhouette_score(X_scaled, clusters))

# 4. Plot clusters & centroids (both on X_scaled!)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis', s=100)
plt.scatter(
    kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
    s=250, c='red', marker='X', label='Centroids'
)
plt.xlabel('Income (scaled)')
plt.ylabel('Spending (scaled)')
plt.title('K-Means Clusters')
plt.legend()
plt.show()
