import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import train_test_split
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage

df = pd.read_csv("CIC_IDS_2017_Cleaned.csv")

# Φιλτράρισμα σπάνιων επιθέσεων για ομοιομορφία
label_counts = df['Label'].value_counts()
valid_labels = label_counts[label_counts > 1000].index
df = df[df['Label'].isin(valid_labels)]

# ΔΕΙΓΜΑΤΟΛΗΨΙΑ 15.000 ΓΡΑΜΜΩΝ
# Χρήση train_test_split για μέγιστη συμβατότητα και σωστή αναλογία κλάσεων
_, sample_df = train_test_split(df, test_size=15000/len(df), stratify=df['Label'], random_state=42)

X = sample_df.drop(columns=['Label'])
y_true = sample_df['Label']

print(f"Μέγεθος δείγματος για ομαδοποίηση: {sample_df.shape[0]} γραμμές.")

# ΤΥΠΟΠΟΙΗΣΗ ΚΑΙ ΜΕΙΩΣΗ ΔΙΑΣΤΑΣΕΩΝ (PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# Δημιουργία φακέλου για την αποθήκευση των αποτελεσμάτων
plots_folder = "Clustering_Plots"
os.makedirs(plots_folder, exist_ok=True)

# Αλγόριθμος K-Means
kmeans_results = []
k_values = [3, 5, 8, 10]
kmeans_scores_dict = {} # Για το γράφημα αξιολόγησης του k

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = km.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, clusters)
    db_score = davies_bouldin_score(X_scaled, clusters)
    kmeans_results.append((k, sil_score, db_score, clusters))
    kmeans_scores_dict[k] = {'sil': sil_score, 'db': db_score}
    print(f"K={k} | Silhouette: {sil_score:.4f} | Davies-Bouldin: {db_score:.4f}")

best_km = max(kmeans_results, key=lambda item: item[1])
print(f" Καλύτερο K-Means βάσει Silhouette με K={best_km[0]}")


# Αλγόριθμος  Hierarchical Clustering 
hierarchical_results = []
for linkage in ['ward', 'average', 'complete']:
    hc = AgglomerativeClustering(n_clusters=5, linkage=linkage)
    clusters = hc.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, clusters)
    db_score = davies_bouldin_score(X_scaled, clusters)
    hierarchical_results.append((linkage, sil_score, db_score, clusters))
    print(f"Linkage='{linkage}' | Silhouette: {sil_score:.4f} | Davies-Bouldin: {db_score:.4f}")

best_hc = max(hierarchical_results, key=lambda item: item[1])
print(f" Καλύτερη Ιεραρχική βάσει Silhouette με Linkage='{best_hc[0]}'")


# Αλγόριθμος DBSCAN 

dbscan_results = []
best_db = None  # Αρχικοποίηση για αποφυγή NameError

for eps in [1.0, 2.0, 5.0]:
    for min_samples in [10, 20]:
        db = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = db.fit_predict(X_scaled)
        
        unique_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
        if unique_clusters > 1:
            sil_score = silhouette_score(X_scaled, clusters)
            db_score = davies_bouldin_score(X_scaled, clusters)
            dbscan_results.append((eps, min_samples, sil_score, db_score, clusters))
            print(f"eps={eps}, min_samples={min_samples} | Βρήκε {unique_clusters} ομάδες | Silhouette: {sil_score:.4f} | DB: {db_score:.4f}")
        else:
            print(f"eps={eps}, min_samples={min_samples} | Δεν βρέθηκαν επαρκείς ομάδες (>1).")

if dbscan_results:
    best_db = max(dbscan_results, key=lambda item: item[2])
    print(f" Καλύτερο DBSCAN βάσει Silhouette: eps={best_db[0]}, min_samples={best_db[1]}")


# Συγκριτικά PCA Scatter Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=best_km[3], palette='tab10', ax=axes[0], s=15, alpha=0.6)
axes[0].set_title(f'K-Means (K={best_km[0]})')

sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=best_hc[3], palette='tab10', ax=axes[1], s=15, alpha=0.6)
axes[1].set_title(f'Hierarchical (Linkage={best_hc[0]})')

sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_true, palette='Set1', ax=axes[2], s=15, alpha=0.6)
axes[2].set_title('Πραγματικά Labels (Ground Truth)')

plt.tight_layout()
plt.savefig(os.path.join(plots_folder, "Clustering_PCA_Results.png"), dpi=300)
plt.close()

# Δενδρόγραμμα για την Ιεραρχική
plt.figure(figsize=(10, 6))
linked = scipy_linkage(X_scaled, method='ward') 
dendrogram(linked, truncate_mode='level', p=5, show_leaf_counts=True)
plt.title('Δενδρόγραμμα Ιεραρχικής Ομαδοποίησης (Ward Linkage)')
plt.xlabel('Ομάδες / Κόμβοι (Μέγεθος)')
plt.ylabel('Ευκλείδεια Απόσταση')
plt.tight_layout()
plt.savefig(os.path.join(plots_folder, "Hierarchical_Dendrogram.png"), dpi=300)
plt.close()

# Καμπύλη Αξιολόγησης Παραμέτρου k στον K-Means
fig, ax1 = plt.subplots(figsize=(8, 5))
color = 'tab:blue'
ax1.set_xlabel('Αριθμός Clusters (k)')
ax1.set_ylabel('Silhouette Score', color=color)
sil_scores_plot = [kmeans_scores_dict[k]['sil'] for k in k_values]
ax1.plot(k_values, sil_scores_plot, marker='o', color=color, linewidth=2, label='Silhouette')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Davies-Bouldin Index', color=color)
db_scores_plot = [kmeans_scores_dict[k]['db'] for k in k_values]
ax2.plot(k_values, db_scores_plot, marker='s', color=color, linewidth=2, linestyle='--', label='Davies-Bouldin')
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Αξιολόγηση Παραμέτρου k στον K-Means')
fig.tight_layout()
plt.savefig(os.path.join(plots_folder, "KMeans_Evaluation_Metrics.png"), dpi=300)
plt.close()


# ΣΥΓΚΡΙΣΗ ΜΕ ΤΗ ΜΕΤΑΒΛΗΤΗ ΣΤΟΧΟ (Crosstabs & Heatmaps)
print("\nΣύγκριση Clusters vs Πραγματικά Labels (Crosstabs) ")

print("\n[Κ-Means] Clusters vs Πραγματικά Labels:")
crosstab_km = pd.crosstab(best_km[3], y_true, rownames=['Cluster ID'], colnames=['Actual Label'])
print(crosstab_km)

print("\n[Hierarchical] Clusters vs Πραγματικά Labels:")
crosstab_hc = pd.crosstab(best_hc[3], y_true, rownames=['Cluster ID'], colnames=['Actual Label'])
print(crosstab_hc)

# Συνάρτηση για τη δημιουργία Heatmaps των Πινάκων Crosstab
def save_crosstab_heatmap(clusters, y_true, title, filename):
    crosstab = pd.crosstab(clusters, y_true, rownames=['Cluster ID'], colnames=['Actual Label'])
    plt.figure(figsize=(12, 6))
    sns.heatmap(crosstab, annot=True, fmt='d', cmap='Blues', linewidths=0.5)
    plt.title(title, fontsize=14)
    plt.xticks(rotation=35, ha='right') 
    plt.tight_layout()
    plt.savefig(os.path.join(plots_folder, filename), dpi=300)
    plt.close() 

# Αποθήκευση των Heatmaps
save_crosstab_heatmap(best_km[3], y_true, f'K-Means (K={best_km[0]}) vs Πραγματικά Labels', 'Crosstab_KMeans.png')
save_crosstab_heatmap(best_hc[3], y_true, f'Hierarchical (Linkage={best_hc[0]}) vs Πραγματικά Labels', 'Crosstab_Hierarchical.png')

if best_db is not None:
    save_crosstab_heatmap(best_db[4], y_true, f'DBSCAN (eps={best_db[0]}, min_samples={best_db[1]}) vs Πραγματικά Labels', 'Crosstab_DBSCAN.png')

print(f"\n Όλα τα γραφήματα και οι πίνακες αποθηκεύτηκαν επιτυχώς στον φάκελο '{plots_folder}'!")
         