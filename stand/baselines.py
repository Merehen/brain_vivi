"""Обязательные baseline для понятий. Новое решение должно их превзойти."""
from __future__ import annotations
import warnings
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")


def gmm_bic(X, kmax=None):
    """Смесь гауссиан с диагональной ковариацией, число компонент по BIC.
    kmax вычисляется из размера выборки: не более n/8 (минимум 8 точек на компоненту)."""
    n = len(X); kmax = kmax or max(2, n // 8)
    best = None
    for k in range(1, kmax + 1):
        g = GaussianMixture(k, covariance_type="diag", random_state=0).fit(X)
        b = g.bic(X)
        if best is None or b < best[0]:
            best = (b, g.predict(X))
    return best[1]


def gmm_tied_bic(X, kmax=None):
    """GMM+BIC с общей полной ковариационной матрицей."""
    n = len(X); kmax = kmax or max(2, n // 8)
    best = None
    for k in range(1, kmax + 1):
        g = GaussianMixture(k, covariance_type="tied", random_state=0,
                            reg_covar=1e-6).fit(X)
        b = g.bic(X)
        if best is None or b < best[0]:
            best = (b, g.predict(X))
    return best[1]


def gmm_full_bic(X, kmax=None):
    """GMM+BIC с полной ковариационной матрицей каждого понятия."""
    n = len(X); kmax = kmax or max(2, n // 8)
    best = None
    for k in range(1, kmax + 1):
        g = GaussianMixture(k, covariance_type="full", random_state=0,
                            reg_covar=1e-6).fit(X)
        b = g.bic(X)
        if best is None or b < best[0]:
            best = (b, g.predict(X))
    return best[1]


def gmm_spherical_bic(X, kmax=None):
    """GMM+BIC со сферическими ковариациями."""
    n = len(X); kmax = kmax or max(2, n // 8)
    best = None
    for k in range(1, kmax + 1):
        g = GaussianMixture(k, covariance_type="spherical", random_state=0,
                            reg_covar=1e-6).fit(X)
        b = g.bic(X)
        if best is None or b < best[0]:
            best = (b, g.predict(X))
    return best[1]


def kmeans_sil(X, kmax=None):
    n = len(X); kmax = kmax or max(3, min(n // 8, 30))
    best = None
    for k in range(2, kmax + 1):
        lab = KMeans(k, n_init=3, random_state=0).fit_predict(X)
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(X, lab)
        if best is None or s > best[0]:
            best = (s, lab)
    return best[1]


def single_cluster(X):
    return np.zeros(len(X), dtype=int)
