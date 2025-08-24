import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll
from scipy.cluster.hierarchy import linkage, dendrogram
import seaborn as sns

X, color = make_swiss_roll(n_samples=500, noise=0.05, random_state=42)

# Clusterização hierárquica
Z = linkage(X, method='ward')

# Plot do swiss roll
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=color, cmap=plt.cm.Spectral)
ax.set_title('Swiss Roll')
plt.savefig('swiss_roll_original.png')
plt.close()

# Dendrograma
plt.figure(figsize=(10, 4))
dendrogram(
    Z,
    truncate_mode='lastp',
    p=20,
    show_leaf_counts=False,
    no_labels=True
)
plt.title('Dendrograma (20 clusters principais)')
plt.xlabel('Agrupamentos')
plt.ylabel('Distância')
plt.tight_layout()
plt.savefig('dendrograma_simplificado.png')
plt.close()

# Mapa de calor associado ao dendrograma
clustermap = sns.clustermap(X, method='ward', cmap='viridis', figsize=(10, 8))
clustermap.figure.suptitle('Mapa de Calor com Dendrograma')
clustermap.savefig('mapa_calor_dendrograma.png')
plt.close()
