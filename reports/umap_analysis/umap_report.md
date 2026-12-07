# SecureMailScope — UMAP Dimensionality Reduction

## Run configuration
- Eligible domains: **992**
- Input model features: **39**
- Input: existing final preprocessed feature matrix (already scaled/encoded)
- Embedding dimensions: **2**
- n_neighbors: **15**
- min_dist: **0.1**
- Metric: **euclidean**
- Random state: **42**
- Existing K-Means / DBSCAN labels were used only to colour the embedding plots.

## Local-neighbourhood trustworthiness
- UMAP trustworthiness (k=15): **0.9670**
- Trustworthiness measures how well local neighbourhood relationships in the original feature space are preserved in the 2D embedding.
- It is a dimensionality-reduction diagnostic, not a clustering score or security-risk metric.
- PCA trustworthiness (k=15): **0.8651**
- t-SNE trustworthiness (k=15): **0.9713**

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
- UMAP is a nonlinear manifold-learning technique that constructs a low-dimensional representation based on neighbourhood relationships.
- n_neighbors controls the approximate local-to-global scale: smaller values emphasize more local structure; larger values consider broader neighbourhoods.
- min_dist controls how tightly points may pack together in the low-dimensional representation; smaller values can create more compact groups.
- UMAP axes have no direct physical meaning. Do not interpret absolute coordinates or global distances between groups as original-space distances.
- Existing cluster labels are overlaid after embedding. UMAP did not train, alter, or validate K-Means or DBSCAN.
- Visible islands or separation do not independently prove that the clusters are correct.
- DBSCAN noise (-1) is displayed separately and is not automatically malicious or insecure.
- DNS configuration features describe the measured SPF/DMARC signals, not complete email security or compliance.

## Files generated
- `umap_coordinates.csv`: one row per domain with UMAP coordinates and existing cluster labels.
- `umap_kmeans_clusters.png`: UMAP projection coloured by existing K-Means labels.
- `umap_dbscan_clusters.png`: UMAP projection coloured by existing DBSCAN labels.
- `embedding_quality_comparison.csv`: trustworthiness for UMAP and, when prior coordinates are available, PCA and t-SNE.

## Limitations
- UMAP results depend on n_neighbors, min_dist, metric, random seed, and the input feature representation.
- A single parameter setting is an exploratory visualisation, not a parameter-optimised or stability-validated embedding.
- Two-dimensional visual separation is not a substitute for quantitative clustering validation.
- No independently verified malicious/safe-domain labels were available; no risk-detection accuracy is estimated.
