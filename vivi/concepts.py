"""Движок понятий (этап 1, версия 3.1).

Сырые наблюдения хранятся как эпизодическая память. Понятия — вывод из
эпизодов, а не отдельное хранилище: любое слияние и расщепление обратимо,
потому что переразбиение всегда считается заново по эпизодам, а идентификаторы
сохраняются сопоставлением со старым разбиением.

Модель: смесь гауссиан с общей диагональной дисперсией v по признакам.
Число понятий и семейство (tied / tied+масштаб) — по BIC.
Масштаб s_k оценивается только при nk >= 2*d; у малых понятий s_k=1.
Так малые виды не подгоняют дисперсию (защита от слияния при дисбалансе),
а крупные с разным масштабом — получают свой.

Онлайн: расстояние Махаланобиса считается в tied-метрике (z_raw, без деления
на s_k). Одна и та же метрика для всех понятий — крупные с s_k≫1 не получают
искусственно заниженного расстояния и не поглощают малые. Порог — квантиль
хи-квадрат уровня 1 - 1/(n+1). Неуверенные точки: id = -1.

Консолидация: warm start от предыдущих центров (если есть) — меньше рестартов
и быстрее сходимость EM. Триггер: удвоение эпизодов или d+1 непонятых точек.

Подобранных под мир констант нет. Вычислительные допуски: _TOL, _ITERS,
_FLOOR, _RESTARTS; перебор k прекращается, когда k вдвое превысил лучший.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2
import json
import os
from sklearn.mixture import GaussianMixture

_TOL = 1e-7
_ITERS = 200
_FLOOR = 1e-9
_RESTARTS = 3
_RESTARTS_WARM = 1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    _THRESHOLDS = json.load(open(os.path.join(ROOT, "configs/worlds.json")))["thresholds"]
except Exception:
    _THRESHOLDS = {"scale_free_count_factor": 2.0, "online_confidence": 1.0,
                   "online_quantile_offset": 1.0}
_SCALE_FREE_FACTOR = float(_THRESHOLDS["scale_free_count_factor"])
_ONLINE_CONFIDENCE = float(_THRESHOLDS.get("online_confidence", 1.0))
_ONLINE_OFFSET = float(_THRESHOLDS.get("online_quantile_offset", 1.0))


def _kpp(X, k, rng):
    n = len(X)
    c = [X[rng.integers(n)]]
    d2 = ((X - c[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        c.append(X[rng.choice(n, p=p)])
        d2 = np.minimum(d2, ((X - c[-1]) ** 2).sum(1))
    return np.array(c)


def _logjoint(X, mu, v, s, logpi):
    d = X.shape[1]
    q = ((X[:, None, :] - mu[None]) ** 2 / v).sum(2)
    return logpi[None] - 0.5 * (q / s[None] + d * np.log(s)[None]
                                + np.log(v).sum() + d * np.log(2 * np.pi))


def _ll(L):
    mx = L.max(1, keepdims=True)
    return float((mx[:, 0] + np.log(np.exp(L - mx).sum(1))).sum()), mx


def _em(X, k, rng, scaled, init_mu=None, scale_free_factor=_SCALE_FREE_FACTOR):
    n, d = X.shape
    if init_mu is not None and len(init_mu) > 0:
        mu = np.empty((k, d))
        m = min(k, len(init_mu))
        mu[:m] = init_mu[:m]
        if k > m:
            mu[m:] = _kpp(X, k - m, rng)
        mu = mu + rng.normal(0, 1e-4, mu.shape)
    else:
        mu = _kpp(X, k, rng)
    v = np.maximum(X.var(0), _FLOOR)
    s = np.ones(k); pi = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(_ITERS):
        L = _logjoint(X, mu, v, s, np.log(pi))
        ll, mx = _ll(L)
        R = np.exp(L - mx); R /= R.sum(1, keepdims=True)
        nk = R.sum(0) + 1e-12
        mu = (R.T @ X) / nk[:, None]
        diff2 = (X[:, None, :] - mu[None]) ** 2
        v = np.maximum((diff2 * R[:, :, None] / s[None, :, None]).sum((0, 1)) / n,
                       _FLOOR * max(X.var(0).max(), _FLOOR))
        if scaled:
            q = (diff2 / v).sum(2)
            sk = (R * q).sum(0) / (d * np.maximum(nk - 1.0, 1.0))
            sk = np.where(nk >= scale_free_factor * d, sk, 1.0)
            sk = np.maximum(sk, 1e-6)
            mask = nk >= scale_free_factor * d
            if mask.any():
                g = (nk[mask] / n * sk[mask]).sum() / max(nk[mask].sum() / n, 1e-12)
                g = max(g, 1e-6)
                sk = np.where(mask, sk / g, 1.0)
                v = v * g
            s = sk
        pi = nk / n
        if abs(ll - prev) <= _TOL * abs(ll):
            break
        prev = ll
    L = _logjoint(X, mu, v, s, np.log(pi))
    return _ll(L)[0], mu, v, s, pi


def fit(X, rng=None, prev_mu=None, scale_free_factor=_SCALE_FREE_FACTOR):
    """Возвращает (labels, mu, v, s, pi, scaled, covariance_type).

    Сравниваются диагональные tied/масштабированные семьи и tied-полная
    ковариация. prev_mu используется как warm start для консолидации.
    """
    rng = rng or np.random.default_rng(0)
    n, d = X.shape
    kmax = max(1, n // (d + 1))
    best = None
    n_restarts = _RESTARTS_WARM if prev_mu is not None else _RESTARTS
    for scaled in (False, True):
        sbest = None
        for k in range(1, kmax + 1):
            cand = None
            for _ in range(n_restarts):
                r = _em(X, k, rng, scaled, init_mu=prev_mu,
                        scale_free_factor=scale_free_factor)
                if cand is None or r[0] > cand[0]:
                    cand = r
            ll, mu, v, s, pi = cand
            lab_tmp = _logjoint(X, mu, v, s, np.log(pi)).argmax(1)
            nk = np.bincount(lab_tmp, minlength=k)
            n_scale = int((nk >= scale_free_factor * d).sum()) if scaled else 0
            p = k * d + (k - 1) + d + max(n_scale - 1, 0)
            bic = -2 * ll + p * np.log(n)
            if sbest is None or bic < sbest[0]:
                sbest = (bic, mu, v, s, pi, k, scaled)
            elif k > 2 * sbest[5]:
                break
        if best is None or sbest[0] < best[0]:
            best = (sbest[0], sbest[1], sbest[2], sbest[3],
                    sbest[4], sbest[5], sbest[6], "diag")

    if n > d + 1:
        ftbest = None
        for k in range(1, kmax + 1):
            kwargs = dict(n_components=k, covariance_type="tied",
                          reg_covar=1e-6, random_state=int(rng.integers(0, 2**31)),
                          n_init=1, max_iter=_ITERS)
            if prev_mu is not None and len(prev_mu) >= k:
                kwargs.update(init_params="random", means_init=np.array(prev_mu[:k]))
            gmm = GaussianMixture(**kwargs).fit(X)
            ll = float(gmm.score(X) * n)
            cov = gmm.covariances_
            p = k * d + (k - 1) + d * (d + 1) // 2
            bic = -2 * ll + p * np.log(n)
            if ftbest is None or bic < ftbest[0]:
                ftbest = (bic, gmm.means_, cov, np.ones(k),
                          gmm.weights_, k, False, "tied_full")
            elif k > 2 * ftbest[5]:
                break
        if ftbest is not None and ftbest[0] < best[0]:
            best = ftbest

    _, mu, v, s, pi, _k, scaled, covariance_type = best
    if covariance_type == "tied_full":
        diff = X[:, None, :] - mu[None, :, :]
        inv = np.linalg.pinv(v)
        q = np.einsum("nkd,dj,nkj->nk", diff, inv, diff)
        lab = np.argmax(np.log(pi)[None, :] - 0.5 * (q + d * np.log(2 * np.pi)
                        + np.linalg.slogdet(v)[1]), axis=1)
    else:
        lab = _logjoint(X, mu, v, s, np.log(pi)).argmax(1)
    return lab, mu, v, s, pi, scaled, covariance_type


class ConceptEngine:
    def __init__(self, seed=0, scale_free_factor=_SCALE_FREE_FACTOR,
                 online_confidence=_ONLINE_CONFIDENCE,
                 online_quantile_offset=_ONLINE_OFFSET):
        self.rng = np.random.default_rng(seed)
        self.X, self.ids, self.arrival = [], [], []
        self.mu = self.v = self.s = self.cid = None
        self.next_id = 0
        self._next_refit = 2
        self._pending = 0
        self.n_refits = 0
        self.scaled = None
        self.covariance_type = "diag"
        self.scale_free_factor = scale_free_factor
        self.online_confidence = online_confidence
        self.online_quantile_offset = online_quantile_offset

    def observe(self, x):
        x = np.asarray(x, float)
        n = len(self.X) + 1
        d = len(x)
        cid = -1
        if self.mu is not None:
            diff = x - self.mu
            if self.covariance_type == "tied_full":
                inv = np.linalg.pinv(self.v)
                z = np.einsum("kd,dj,kj->k", diff, inv, diff)
            else:
                z = ((diff ** 2) / self.v).sum(1)
            j = int(z.argmin())
            tail = (self.online_confidence / (n + self.online_quantile_offset))
            if z[j] <= chi2.ppf(1 - tail, d):
                cid = int(self.cid[j])
        self.X.append(x); self.ids.append(cid); self.arrival.append(cid)
        if cid < 0:
            self._pending += 1
        if n >= self._next_refit or self._pending >= d + 1:
            self.consolidate()
            self._next_refit = max(self._next_refit, 2 * n)
        return cid

    def consolidate(self):
        X = np.array(self.X)
        if len(X) < X.shape[1] + 1:
            return
        prev_mu = self.mu
        lab, mu, v, s, pi, scaled, covariance_type = fit(
            X, self.rng, prev_mu=prev_mu, scale_free_factor=self.scale_free_factor)
        old = np.array(self.ids)
        new_u = np.unique(lab); old_u = np.unique(old[old >= 0])
        mapping = {}
        if len(old_u):
            M = np.array([[((lab == nu) & (old == ou)).sum() for ou in old_u] for nu in new_u])
            rows, cols = linear_sum_assignment(-M)
            for r, c in zip(rows, cols):
                if M[r, c] > 0:
                    mapping[new_u[r]] = old_u[c]
        for nu in new_u:
            if nu not in mapping:
                mapping[nu] = self.next_id; self.next_id += 1
        self.next_id = max(self.next_id, max(mapping.values()) + 1) if mapping else self.next_id
        self.ids = [mapping[l] for l in lab]
        self.mu = mu[new_u]; self.v = v; self.s = s[new_u]
        self.cid = np.array([mapping[k] for k in new_u])
        self.scaled = scaled
        self.covariance_type = covariance_type
        self._pending = 0
        self.n_refits += 1


def run_stream(X):
    """{'final': метки после последней консолидации,
        'online': метки, выданные при поступлении (-1 = «не знаю»)}"""
    e = ConceptEngine()
    for x in X:
        e.observe(x)
    e.consolidate()
    return {"final": np.array(e.ids), "online": np.array(e.arrival)}
