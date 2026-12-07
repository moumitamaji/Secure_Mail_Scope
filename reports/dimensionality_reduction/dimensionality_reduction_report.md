# SecureMailScope — PCA and t-SNE Dimensionality Reduction

## Run configuration
- Eligible domains: **992**
- Input model features: **39**
- Input: existing final preprocessed feature matrix (already scaled/encoded)
- t-SNE perplexity: **30**
- t-SNE iterations: **1000**
- Random seed: **42** (unless changed at runtime)
- Existing K-Means / DBSCAN labels were used only to colour the embedding plots.

## PCA explained variance
- First principal component: **16.50%**
- First two components combined: **31.50%**
- Components needed for at least 80% variance: **9**
- Components needed for at least 90% variance: **12**
- Components needed for at least 95% variance: **15**

## Existing cluster labels shown in the plots
### K-Means Standard k=8
| Cluster | Domains |
|---:|---:|
| 0 | 239 |
| 1 | 158 |
| 2 | 376 |
| 3 | 15 |
| 4 | 178 |
| 5 | 9 |
| 6 | 5 |
| 7 | 12 |

### DBSCAN Standard
| Label | Domains |
|---:|---:|
| Noise (-1) | 262 |
| Cluster 0 | 228 |
| Cluster 1 | 400 |
| Cluster 2 | 48 |
| Cluster 3 | 54 |

## Interpretation guidance
- PCA is a linear transformation. PC1 and PC2 capture the largest directions of variation, but a 2D PCA plot may not preserve all structure.
- The cumulative explained variance is reported in `pca_explained_variance.csv`; use it to judge how much information the 2D projection retains.
- t-SNE is a nonlinear visualisation method. Its axes have no direct physical meaning, and distances between well-separated groups / global geometry should not be over-interpreted.
- t-SNE often emphasizes local neighbourhood structure; apparent islands do not establish independently validated clusters.
- Cluster labels are existing labels overlaid after embedding. PCA and t-SNE did not train, alter, or validate the clustering models.
- DBSCAN noise (-1) is displayed separately and is not automatically malicious or insecure.
- DNS configuration features describe only the measured SPF/DMARC signals, not complete email security or compliance.

## Files generated
- `embedding_coordinates.csv`: one row per domain with PCA, t-SNE and existing cluster labels.
- `pca_explained_variance.csv`: variance ratio and cumulative variance for every principal component.
- `pca_explained_variance.png`: scree and cumulative explained variance plot.
- `pca_kmeans_clusters.png`, `pca_dbscan_clusters.png`: PCA projection coloured by existing labels.
- `tsne_kmeans_clusters.png`, `tsne_dbscan_clusters.png`: t-SNE projection coloured by existing labels.

## Limitations
- The t-SNE embedding depends on perplexity, random seed, optimisation settings and the input feature representation.
- 2D visual separation is not a substitute for quantitative validation or stability testing.
- No independently verified malicious / safe domain labels were available; no risk-detection accuracy is estimated.
