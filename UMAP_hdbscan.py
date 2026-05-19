import numpy as np
import hdbscan
import umap
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# ==============================
# 1. 加载节点特征
# ==============================
features_path = 'E:/GraphSage_pkl/graphsage_npy/result.npy'  # 你的 GraphSAGE 45维特征
X = np.load(features_path)
print(f"Loaded features shape: {X.shape}")

# ==============================# 2. UMAP 降维 (可选)
# ==============================
umap_reduction = True
if umap_reduction:
    reducer = umap.UMAP(n_components=16, random_state=42)  # 降到 16 维，可以根据需要调整
    X_reduced = reducer.fit_transform(X)
    print(f"UMAP reduced features shape: {X_reduced.shape}")
else:
    X_reduced = X

# ==============================
# 3. HDBSCAN 聚类
# ==============================
clusterer = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=3, prediction_data=True)
cluster_labels = clusterer.fit_predict(X_reduced)
n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
noise_ratio = np.sum(cluster_labels == -1) / len(cluster_labels)

print(f"HDBSCAN clustering done. n_clusters: {n_clusters}, noise_ratio: {noise_ratio:.4f}")

# ==============================
# 4. 聚类指标
# ==============================
# 注意 Silhouette 要剔除噪声点
mask = cluster_labels != -1
if np.sum(mask) > 1:
    sil = silhouette_score(X_reduced[mask], cluster_labels[mask])
else:
    sil = np.nan
ch = calinski_harabasz_score(X_reduced[mask], cluster_labels[mask]) if np.sum(mask) > 1 else np.nan
db = davies_bouldin_score(X_reduced[mask], cluster_labels[mask]) if np.sum(mask) > 1 else np.nan

print("\n=== 聚类指标 (剔除噪声点) ===")
print(f"Silhouette Score: {sil:.4f}")
print(f"Calinski-Harabasz Index: {ch:.4f}")
print(f"Davies-Bouldin Index: {db:.4f}")

# ==============================
# 5. 保存聚类标签
# ==============================
# np.save('E:/GraphSage_pkl/graphsage_npy/HDBSCAN_labels.npy', cluster_labels)
# print("HDBSCAN 聚类标签已保存到 HDBSCAN_labels.npy")
