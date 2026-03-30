import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.cluster import KMeans

# FORCE THE WINDOW TO APPEAR
plt.switch_backend('TkAgg') 

np.random.seed(42)

# 1. Create Data
sizes = [85, 95, 80, 90, 75, 90, 85]
G = nx.stochastic_block_model(sizes, np.full((7, 7), 0.05) + np.eye(7)*0.25, seed=42)
base_pos = nx.spring_layout(G, seed=42)
xy = np.array([base_pos[n] for n in G.nodes()])

# 2. Set K (Change this to 3 for Part 2!)
k_value = 7 

# 3. Run KMeans
kmeans = KMeans(n_clusters=k_value, random_state=42, n_init=10)
labels = kmeans.fit_predict(xy)
centroids = kmeans.cluster_centers_

# 4. Plotting
fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(xy[:, 0], xy[:, 1], c=labels, s=20, cmap='viridis')
ax.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, label='Centroids')
ax.set_title(f"K-Means Clustering (k={k_value})")
plt.legend()

print(f"\n--- SUCCESS! Results for k={k_value} ---")
print(pd.Series(labels).value_counts().sort_index())
print("\nCLOSE THE PLOT WINDOW TO FINISH THE SCRIPT.")

plt.show() # This will now pause the script until you close the window