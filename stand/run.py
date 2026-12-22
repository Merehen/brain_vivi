"""Прогон стенда: python3 -m stand.run --phase dev|test [--partial] --systems gmm_bic,kmeans_sil

test открывается один раз: перед прогоном пишется reports/test.lock с хешем
конфига, кода стенда и КОДА ПРОГОНЯЕМЫХ СИСТЕМ — движок входит в замок.
Запуск test с кодом, отличающимся от замка, запрещён; повторный полный прогон
запрещён (--force только осознанно).

--partial (только test): после каждого зерна пишется контрольная точка
reports/test_partial_<epoch>.json (поля partial, results, progress по зёрнам).
Прерванный прогон продолжается повторным запуском той же команды: готовые
миры пропускаются, начатый мир докручивается с сохранённого зерна.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from stand.worlds import generate
from stand.metrics import score, score_online
from stand import baselines

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEMS = {"gmm_bic": baselines.gmm_bic,
           "gmm_tied_bic": baselines.gmm_tied_bic,
           "gmm_full_bic": baselines.gmm_full_bic,
           "gmm_spherical_bic": baselines.gmm_spherical_bic,
           "kmeans_sil": baselines.kmeans_sil,
           "single": baselines.single_cluster}


def fingerprint(names=()):
    """Хеш конфигурации, кода стенда и кода всех пользовательских систем:
    движок и любая система, влияющая на результат, входят в замок."""
    h = hashlib.sha256()
    for f in ("configs/worlds.json", "stand/worlds.py", "stand/metrics.py",
              "stand/baselines.py", "stand/run.py"):
        h.update(open(os.path.join(ROOT, f), "rb").read())
    for sname in sorted(set(names)):
        if ":" in sname:                     # пользовательская система "пакет.модуль:функция"
            mod = sname.split(":", 1)[0]
            top = os.path.join(ROOT, mod.split(".")[0])
            if os.path.isdir(top):           # весь пакет: движок может состоять из нескольких модулей
                files = sorted(os.path.join(dp, f) for dp, dn, fn in os.walk(top)
                               if "__pycache__" not in dp for f in fn if f.endswith(".py"))
            elif os.path.exists(top + ".py"):
                files = [top + ".py"]
            else:
                sys.exit(f"модуль системы {sname!r} не найден: {top}")
            h.update(sname.encode())
            for fpath in files:
                h.update(os.path.relpath(fpath, ROOT).replace(os.sep, "/").encode())
                h.update(open(fpath, "rb").read())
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
        bad = {"ari": 0.0, "ratio": 0.0, "purity": 0.0,
               "kind_recall": 0.0, "strict": False,
               "collapse": True, "error": repr(e)}
        return {"": bad}


def _aggregate(rows, acc):
    good = [r["ari"] >= acc["min_ari"] and acc["ratio_lo"] <= r["ratio"] <= acc["ratio_hi"]
        and r.get("coverage", 1.0) >= acc["min_coverage"]
        and r.get("kind_recall", 1.0) >= acc.get("min_kind_recall", 1.0)
        for r in rows]
    return {"ari": float(np.mean([r["ari"] for r in rows])),
            "ratio": float(np.mean([r["ratio"] for r in rows])),
            "purity": float(np.mean([r["purity"] for r in rows])),
        "kind_recall": float(np.mean([r.get("kind_recall", 1.0) for r in rows])),
        "strict_share": float(np.mean([r.get("strict", True) for r in rows])),
            "collapse_share": float(np.mean([r["collapse"] for r in rows])),
            "coverage": float(np.mean([r.get("coverage", 1.0) for r in rows])),
            "ok_share": float(np.mean(good)),
            "accepted": bool(np.mean(good) >= acc["seed_share"]
                             and np.mean([r["collapse"] for r in rows]) <= acc["max_collapse_share"]),
            "n_seeds": len(rows)}


def _summarize_world(seed_outputs, acc):
    """Агрегаты по всем режимам мира; формулы совпадают с исходным evaluate."""
    res = {}
    for mode in sorted({k for a in seed_outputs for k in a}):
        rows = [a.get(mode, a.get("")) for a in seed_outputs]
        res[mode] = _aggregate(rows, acc)
    return res


def _save_ckpt(path, meta, ckpt, done=False):
    """Атомарная запись контрольной точки (tmp + rename), чтобы прерывание
    не оставляло битый файл."""
    d = dict(meta)
    d.update({"partial": not done, "results": ckpt["results"], "progress": ckpt["progress"]})
    if done:
        d["done"] = True
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def _find_partial(fp, names):
    """Новейшая незавершённая контрольная точка с тем же fingerprint и набором систем."""
    rep = os.path.join(ROOT, "reports")
    best = None
    for fn in sorted(os.listdir(rep)):
        if not re.fullmatch(r"test_partial_\d+\.json", fn):
            continue
        try:
            d = json.load(open(os.path.join(rep, fn)))
        except Exception:
            continue
        if (d.get("fingerprint") == fp and set(d.get("systems", [])) == set(names)
                and not d.get("done")):
            best = (fn, d)
    return best


def evaluate(cfg, phase, names, ckpt=None, on_update=None):
    spec = cfg[phase]; acc = cfg["accept"]
    ckpt = ckpt or {"results": {s: {} for s in names}, "progress": {}}
    out = {s: dict(ckpt["results"].get(s, {})) for s in names}
    with ProcessPoolExecutor() as pool:
      for sname in names:
        res = out[sname]
        for w, p in spec["worlds"].items():
            n = spec["seeds_per_world"]
            done_keys = {k for k in res if k == w or k.startswith(w + "/")}
            if done_keys and all(res[k].get("n_seeds", 0) >= n for k in done_keys):
                continue                                   # мир уже готов — пропускаем (resume)
            key = f"{sname}|{w}"
            seeds = {int(i): r for i, r in ckpt["progress"].get(key, [])}   # индекс зерна -> строка метрик
            todo = [i for i in range(n) if i not in seeds]
            if seeds:
                print(f"  продолжение {w}: готово зёрен {len(seeds)} из {n}")
            futs = {pool.submit(_one, (sname, spec["seed_base"] + i, p)): i for i in todo}
            for fut in as_completed(futs):
                seeds[futs[fut]] = fut.result()
                ckpt["progress"][key] = [[i, seeds[i]] for i in sorted(seeds)]
                if on_update:
                    on_update()
            assert sorted(seeds) == list(range(n)), "набор зёрен неполон или с повторами"
            for mode, agg in _summarize_world([seeds[i] for i in range(n)], acc).items():
                res[w + ("/" + mode if mode else "")] = agg
            ckpt["progress"].pop(f"{sname}|{w}", None)
            ckpt["results"][sname] = res
            if on_update:
                on_update()
        out[sname] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["dev", "test", "test_v1_retired", "dev_v2", "test_v2"])
    ap.add_argument("--systems", default="gmm_bic,kmeans_sil,single")
    ap.add_argument("--partial", action="store_true",
                    help="test: контрольные точки по зёрнам и продолжение прерванного прогона")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seeds", type=int, default=None,
                    help="переопределить seeds_per_world для dev/dev_v2 smoke-прогона")
    a = ap.parse_args()
    if a.phase == "test":
        sys.exit("старая фаза test снята с эксплуатации: используйте test_v1_retired для справки")
    if a.phase == "test_v1_retired":
        sys.exit("test v1 исторический; прямой прогон запрещён")
    if a.partial and a.phase not in ("test", "test_v2"):
        sys.exit("--partial применяется только к фазе test/test_v2")
    cfg = json.load(open(os.path.join(ROOT, "configs/worlds.json")))
    if a.phase == "test_v2":
        spec = cfg["test_v2"]
        if (spec.get("seed_base") is None or spec.get("seeds_per_world") is None
                or not spec.get("worlds")):
            sys.exit("test_v2 не назначен пользователем: seed_base, seeds_per_world и worlds должны быть заданны и заморожены до запуска")
    if a.seeds is not None:
        if a.phase not in ("dev", "dev_v2"):
            sys.exit("--seeds разрешён только для dev/dev_v2")
        cfg[a.phase]["seeds_per_world"] = a.seeds
    names = a.systems.split(",")
    fp = fingerprint(names)
    lock_path = os.path.join(ROOT,
                             "reports/test_v2.lock" if a.phase == "test_v2"
                             else "reports/test.lock")

    ckpt = {"results": {s: {} for s in names}, "progress": {}}
    ckpt_path, meta = None, None
    if a.phase in ("test", "test_v2"):
        lock = json.load(open(lock_path)) if os.path.exists(lock_path) else None
        if lock is not None and lock.get("fingerprint") != fp and not a.force:
            sys.exit(f"код изменился после открытия test (замок {lock['fingerprint'][:16]}…, "
                     f"сейчас {fp[:16]}…). Отказ.")
        if lock is None:
            json.dump({"fingerprint": fp, "systems": names,
                       "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, open(lock_path, "w"))
        elif not a.partial and not a.force:
            sys.exit("test уже открыт (reports/test.lock). Повтор запрещён; "
                     "продолжение прерванного прогона — --partial.")
        if a.partial:
            meta = {"phase": "test", "fingerprint": fp, "systems": names}
            found = _find_partial(fp, names)
            if lock is not None and found is None:
                sys.exit("test уже открыт, но незавершённой совместимой контрольной "
                         "точки нет. Отказ.")
            if found:
                fn, d = found
                ckpt_path = os.path.join(ROOT, "reports", fn)
                ckpt = {"results": d.get("results", {}), "progress": d.get("progress", {})}
                ready = sum(len(v) for v in ckpt["results"].values())
                print(f"продолжение контрольной точки {fn}: готово агрегатов {ready}")
            else:
                ckpt_path = os.path.join(ROOT, f"reports/test_partial_{int(time.time())}.json")
                _save_ckpt(ckpt_path, meta, ckpt)   # точка существует с самого начала прогона

    res = evaluate(cfg, a.phase, names, ckpt,
                   on_update=(lambda: _save_ckpt(ckpt_path, meta, ckpt)) if ckpt_path else None)
    if a.phase in ("test", "test_v2") and fingerprint(names) != fp and not a.force:
        sys.exit("код изменился в течение test-прогона — отчёт не записан.")
    rep = {"phase": a.phase, "fingerprint": fp, "systems": names, "results": res}
    path = os.path.join(ROOT, f"reports/{a.phase}_{int(time.time())}.json")
    json.dump(rep, open(path, "w"), indent=1)
    if ckpt_path:
        _save_ckpt(ckpt_path, meta, ckpt, done=True)
    for s, r in res.items():
        print(f"== {s}: принято {sum(v['accepted'] for v in r.values())}/{len(r)} миров")
        for w, v in r.items():
            print(f"  {w:14} ARI={v['ari']:.2f} ratio={v['ratio']:.2f} pur={v['purity']:.2f} "
                  f"kr={v['kind_recall']:.2f} cov={v['coverage']:.2f} "
                  f"ok={v['ok_share']:.2f} strict={v['strict_share']:.2f} "
                  f"collapse={v['collapse_share']:.2f} "
                  f"{'OK' if v['accepted'] else 'FAIL'}")
    print("fingerprint", rep["fingerprint"][:16], "->", path)


if __name__ == "__main__":
    main()
