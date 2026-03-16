# Clustering Analysis for Air Quality Data
# This script performs clustering analysis on the cleaned air quality dataset using PCA and K-Means.

# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load the cleaned dataset
df = pd.read_csv('clean_air_quality.csv')
print("Dataset loaded successfully. Shape:", df.shape)

# Step 2: Select pollutant features
features = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
X = df[features]
print("Selected features:", features)

# Step 3: Apply StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Data standardized.")

# Step 4: Dimensionality Reduction using PCA

# 4.1 Fit PCA model
pca = PCA()
pca.fit(X_scaled)
explained_variance = pca.explained_variance_ratio_
print("PCA fitted. Explained variance ratios:", explained_variance)

# 4.2 Plot explained variance ratio
plt.figure(figsize=(8, 6))
plt.plot(range(1, len(explained_variance) + 1), explained_variance.cumsum(), marker='o', linestyle='--')
plt.title('Explained Variance Ratio (Cumulative)')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid(True)
plt.savefig('explained_variance_ratio.png')
plt.close()

# 4.3 Reduce features to 2 principal components
pca_2 = PCA(n_components=2)
X_pca = pca_2.fit_transform(X_scaled)
print("Data reduced to 2 principal components.")

# 4.4 Create PCA scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5)
plt.title('PCA Scatter Plot (2 Components)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True)
plt.savefig('pca_scatter_plot.png')
plt.close()

# 5.1 Use the Elbow Method to determine optimal number of clusters
inertias = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(8, 6))
plt.plot(k_range, inertias, marker='o', linestyle='--')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.grid(True)
plt.savefig('elbow_method.png')
plt.close()

# Based on the elbow plot, we can choose an optimal k (e.g., where the curve starts to flatten)
# For this analysis, we'll assume k=3 as a reasonable choice, but in practice, inspect the plot
optimal_k = 3
print(f"Assuming optimal number of clusters: {optimal_k}")

# 5.2 Train KMeans model
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)
print("K-Means clustering completed.")

# 5.3 Assign cluster labels to the dataset
df['Cluster'] = clusters
print("Cluster labels assigned to dataset.")

# Step 6: Visualize clusters using PCA scatter plot
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='viridis', alpha=0.7)
plt.title('Clusters Visualized in PCA Space')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster')
plt.grid(True)
plt.savefig('clusters_pca_visualization.png')
plt.close()

# Step 7: Save dataset with cluster labels
df.to_csv('clustered_air_quality.csv', index=False)
print("Dataset with cluster labels saved as 'clustered_air_quality.csv'")