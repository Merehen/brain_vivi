from __future__ import annotations
import numpy as np


def _comb2(x):
    return x * (x - 1) / 2.0


def ari(a, b):
    a = np.asarray(a); b = np.asarray(b)
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    t = np.zeros((len(ua), len(ub)))
    np.add.at(t, (ia, ib), 1)
    sij = _comb2(t).sum(); sa = _comb2(t.sum(1)).sum(); sb = _comb2(t.sum(0)).sum()
    n = _comb2(len(a)); exp = sa * sb / n if n else 0
    mx = (sa + sb) / 2
    return 1.0 if mx == exp else float((sij - exp) / (mx - exp))


def purity(truth, pred):
    truth = np.asarray(truth); pred = np.asarray(pred); tot = 0
    for c in np.unique(pred):
        _, cnt = np.unique(truth[pred == c], return_counts=True)
        tot += cnt.max()
    return tot / len(truth)


def score(truth, pred):
    truth = np.asarray(truth); pred = np.asarray(pred)
    K = len(set(truth)); n = len(set(pred))
    r = n / K
    kind_recall = 0.0
    if len(truth):
        recovered = 0
        for kind in np.unique(truth):
            where = truth == kind
            clusters, counts = np.unique(pred[where], return_counts=True)
            if len(clusters):
                j = int(np.argmax(counts))
                cluster = clusters[j]
                cluster_mask = pred == cluster
                overlap = float(np.mean(truth[cluster_mask] == kind))
                if counts[j] / float(where.sum()) >= 0.8 and overlap >= 0.8:
                    recovered += 1
        kind_recall = recovered / float(K)
    return {"ari": ari(truth, pred), "ratio": r, "purity": purity(truth, pred),
            "kind_recall": kind_recall,
            "strict": bool(kind_recall >= 1.0 and r >= 0.8 and r <= 1.25),
            "collapse": r < 0.5}


def score_online(truth, pred):
    """Онлайн-метки (-1 = «не знаю») оцениваются на второй половине потока
    (после того как система увидела первую): ARI считается только по ответившим,
    восстановление вида требует ответов на все его точки оцениваемой части.
    Покрытие отдельно не заменяет kind_recall."""
    truth = np.asarray(truth); pred = np.asarray(pred)
    h = len(truth) // 2
    t, p = truth[h:], pred[h:]
    ans = p >= 0
    cov = float(ans.mean())
    if ans.sum() < 2:
        return {"ari": 0.0, "ratio": 0.0, "purity": 0.0,
                "kind_recall": 0.0, "strict": False,
                "collapse": True, "coverage": cov}
    tt, pp = t[ans], p[ans]
    all_kinds = np.unique(t)
    r = len(set(pp)) / len(all_kinds)
    recovered = 0
    for kind in all_kinds:
        kind_all = t == kind
        kind_answered = kind_all & ans
        answered_count = int(kind_answered.sum())
        total_count = int(kind_all.sum())
        if answered_count == 0:
            continue
        clusters, counts = np.unique(p[kind_answered], return_counts=True)
        j = int(np.argmax(counts))
        cluster = clusters[j]
        coverage_kind = answered_count / float(total_count)
        overlap = float(np.mean(t[p == cluster] == kind)) if np.any(p == cluster) else 0.0
        if coverage_kind >= 0.8 and counts[j] / float(answered_count) >= 0.8 and overlap >= 0.8:
            recovered += 1
    kind_recall = recovered / float(len(all_kinds))
    return {"ari": ari(tt, pp), "ratio": r, "purity": purity(tt, pp),
            "kind_recall": kind_recall,
            "strict": bool(kind_recall >= 1.0 and r >= 0.8 and r <= 1.25 and cov >= 0.9),
            "collapse": r < 0.5, "coverage": cov}
