"""Генератор миров для проверки формирования понятий.

Истина — метка вида у каждой точки. Мир задаётся только безразмерными
параметрами; алгоритмам они не передаются.

params:
  kinds        число видов
  n_inf        информативных признаков
  extra        чисто шумовых признаков (без сигнала)
  m            множитель внутривидового разброса всех признаков
  sigma_spread разброс масштаба между видами (лог-нормальный, 0 = одинаковый)
  imbalance    если True, каждый второй вид имеет в 10 раз меньше точек
  replace_inf  номер (1..) информативного признака, заменённого шумом
  drift        дрейф средних видов за время потока (в базовых сигмах)
  min_sep      минимальное расстояние между средними видов, в базовых сигмах
  n_per_kind   точек на вид
"""
from __future__ import annotations
import numpy as np


def generate(seed: int, p: dict):
    rng = np.random.default_rng(seed)
    K = int(p["kinds"]); d = int(p["n_inf"]); extra = int(p.get("extra", 0))
    m = float(p.get("m", 1.0)); min_sep = float(p.get("min_sep", 6.0))
    n_per = int(p.get("n_per_kind", 50))
    spread = float(p.get("sigma_spread", 0.0))
    box = 3.5 * max(1.0, (K / 8) ** (1.0 / d)) if d else 1.0
    means = []
    tries = 0
    while len(means) < K:
        c = rng.uniform(-box, box, d)
        tries += 1
        if all(np.linalg.norm(c - q) >= min_sep for q in means) or tries > 50000:
            means.append(c)
    means = np.array(means)
    scales = np.exp(rng.normal(0, spread, K)) if spread > 0 else np.ones(K)
    counts = [max(2, n_per // 10) if (p.get("imbalance") and k % 2) else n_per
              for k in range(K)]
    labels = np.repeat(np.arange(K), counts)
    rng.shuffle(labels)
    N = len(labels)
    dim = d + extra
    X = np.zeros((N, dim))
    drift = float(p.get("drift", 0.0))
    ddir = rng.normal(size=(K, d)); ddir /= np.linalg.norm(ddir, axis=1, keepdims=True)
    rep = int(p.get("replace_inf", 0))
    for i, k in enumerate(labels):
        mu = means[k] + drift * ddir[k] * (i / N)
        row = rng.normal(mu, m * scales[k], d)
        if rep:
            row[rep - 1] = rng.normal(0, m * scales[k])
        X[i, :d] = row
        if extra:
            X[i, d:] = rng.normal(0, m, extra)
    return X, labels
