"""Прогон стенда: python3 -m stand.run --phase dev|test --systems gmm_bic,kmeans_sil

test: открывается один раз; перед прогоном пишется reports/test.lock с хешем
конфига и кода стенда, повторный запуск отказывает (--force только осознанно).
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from stand.worlds import generate
from stand.metrics import score, score_online
from stand import baselines

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEMS = {"gmm_bic": baselines.gmm_bic, "kmeans_sil": baselines.kmeans_sil,
           "single": baselines.single_cluster}


def fingerprint():
    h = hashlib.sha256()
    for f in ("configs/worlds.json", "stand/worlds.py", "stand/metrics.py",
              "stand/baselines.py", "stand/run.py"):
        h.update(open(os.path.join(ROOT, f), "rb").read())
    return h.hexdigest()


def load_system(name):
    if name in SYSTEMS:
        return SYSTEMS[name]
    mod, fn = name.split(":")           # пользовательская система "пакет.модуль:функция"
    sys.path.insert(0, ROOT)
    return getattr(__import__(mod, fromlist=[fn]), fn)


def _one(args):
    """Система возвращает метки либо словарь {режим: метки}; режим 'online' оценивается
    по score_online (с покрытием), остальные — по score."""
    sname, seed, p = args
    X, y = generate(seed, p)
    try:
        out = load_system(sname)(X)
        if not isinstance(out, dict):
            out = {"": out}
        return {k: (score_online(y, v) if k.startswith("online") else score(y, v))
                for k, v in out.items()}
    except Exception as e:
        bad = {"ari": 0.0, "ratio": 0.0, "purity": 0.0, "collapse": True, "error": repr(e)}
        return {"": bad}


def evaluate(cfg, phase, names):
    spec = cfg[phase]; acc = cfg["accept"]; out = {}
    with ProcessPoolExecutor() as pool:
      for sname in names:
        res = {}
        for w, p in spec["worlds"].items():
            jobs = [(sname, spec["seed_base"] + i, p) for i in range(spec["seeds_per_world"])]
            allrows = list(pool.map(_one, jobs))
            for mode in sorted({k for a in allrows for k in a}):
              rows = [a.get(mode, a.get("")) for a in allrows]
              good = [r["ari"] >= acc["min_ari"] and acc["ratio_lo"] <= r["ratio"] <= acc["ratio_hi"]
                      and r.get("coverage", 1.0) >= acc["min_coverage"] for r in rows]
              res[w + ("/" + mode if mode else "")] = {"ari": float(np.mean([r["ari"] for r in rows])),
                      "ratio": float(np.mean([r["ratio"] for r in rows])),
                      "purity": float(np.mean([r["purity"] for r in rows])),
                      "collapse_share": float(np.mean([r["collapse"] for r in rows])),
                      "coverage": float(np.mean([x.get("coverage", 1.0) for x in rows])),
                      "ok_share": float(np.mean(good)),
                      "accepted": bool(np.mean(good) >= acc["seed_share"]
                                       and np.mean([r["collapse"] for r in rows]) <= acc["max_collapse_share"])}
        out[sname] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["dev", "test"])
    ap.add_argument("--systems", default="gmm_bic,kmeans_sil,single")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(ROOT, "configs/worlds.json")))
    lock = os.path.join(ROOT, "reports/test.lock")
    if a.phase == "test":
        if os.path.exists(lock) and not a.force:
            sys.exit("test уже открыт (reports/test.lock). Повтор запрещён.")
        json.dump({"fingerprint": fingerprint(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                  open(lock, "w"))
    res = evaluate(cfg, a.phase, a.systems.split(","))
    rep = {"phase": a.phase, "fingerprint": fingerprint(), "results": res}
    path = os.path.join(ROOT, f"reports/{a.phase}_{int(time.time())}.json")
    json.dump(rep, open(path, "w"), indent=1)
    for s, r in res.items():
        print(f"== {s}: принято {sum(v['accepted'] for v in r.values())}/{len(r)} миров")
        for w, v in r.items():
            print(f"  {w:10} ARI={v['ari']:.2f} ratio={v['ratio']:.2f} pur={v['purity']:.2f} "
                  f"cov={v['coverage']:.2f} ok={v['ok_share']:.2f} collapse={v['collapse_share']:.2f} "
                  f"{'OK' if v['accepted'] else 'FAIL'}")
    print("fingerprint", rep["fingerprint"][:16], "->", path)


if __name__ == "__main__":
    main()
