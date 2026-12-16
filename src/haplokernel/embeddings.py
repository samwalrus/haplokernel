"""Non-linear embedding baselines (RBF Kernel PCA, Isomap, UMAP, Autoencoder)."""

from __future__ import annotations

import warnings
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.decomposition import KernelPCA
from sklearn.manifold import Isomap
from sklearn.neural_network import MLPRegressor


def _standardize_dosages(dosages: np.ndarray, mafs: np.ndarray, min_maf: float = 0.05) -> np.ndarray:
    mask = mafs >= min_maf
    G = dosages[:, mask].astype(np.float64)
    p = G.mean(axis=0) / 2.0
    sd = np.sqrt(2.0 * p * (1.0 - p))
    valid = sd > 1e-8
    Z = (G[:, valid] - 2.0 * p[valid][None, :]) / sd[valid][None, :]
    return Z


def rbf_kpca_on_snps(
    dosages: np.ndarray, mafs: np.ndarray, n_components: int = 10, min_maf: float = 0.05
) -> np.ndarray:
    """RBF Kernel PCA directly on standardized common SNP dosages (median heuristic gamma)."""
    Z = _standardize_dosages(dosages, mafs, min_maf=min_maf)
    dists_sq = pdist(Z, metric="sqeuclidean")
    med_sq = float(np.median(dists_sq))
    gamma = 1.0 / (med_sq + 1e-12)
    kpca = KernelPCA(n_components=n_components, kernel="rbf", gamma=gamma, eigen_solver="dense")
    return kpca.fit_transform(Z)


def isomap_on_snps(
    dosages: np.ndarray,
    mafs: np.ndarray,
    n_components: int = 10,
    n_neighbors: int = 15,
    min_maf: float = 0.05,
) -> np.ndarray:
    """Isomap geodesic manifold embedding on standardized common SNP dosages."""
    Z = _standardize_dosages(dosages, mafs, min_maf=min_maf)
    iso = Isomap(n_neighbors=n_neighbors, n_components=n_components)
    return iso.fit_transform(Z)


def umap_embedding(
    features: np.ndarray, n_components: int = 10, n_neighbors: int = 15, seed: int = 42
) -> np.ndarray:
    """UMAP non-linear manifold embedding."""
    import umap

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            random_state=seed,
        )
        return reducer.fit_transform(features)


def bottleneck_autoencoder_embedding(
    features: np.ndarray,
    n_components: int = 10,
    hidden_dim: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Feedforward bottleneck autoencoder trained to reconstruct input genetic features.

    Uses a symmetric MLP (input -> hidden_dim -> n_components -> hidden_dim -> input)
    and extracts the middle bottleneck activations as the non-linear latent representation.
    """
    X = features.astype(np.float64)
    X_mean = X.mean(axis=0, keepdims=True)
    X_std = X.std(axis=0, keepdims=True) + 1e-8
    X_norm = (X - X_mean) / X_std

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ae = MLPRegressor(
            hidden_layer_sizes=(hidden_dim, n_components, hidden_dim),
            activation="tanh",
            max_iter=400,
            early_stopping=False,
            random_state=seed,
            alpha=1e-3,
        )
        ae.fit(X_norm, X_norm)

    # Forward pass to bottleneck layer (layer index 1)
    h1 = np.tanh(X_norm @ ae.coefs_[0] + ae.intercepts_[0])
    bottleneck = np.tanh(h1 @ ae.coefs_[1] + ae.intercepts_[1])
    return bottleneck
