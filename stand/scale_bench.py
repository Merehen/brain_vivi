"""Отдельная лестница масштаба: время и устойчивость, без acceptance-качества."""
from __future__ import annotations

import argparse
import json
import os
import time
import tracemalloc

import numpy as np

from stand.worlds import generate
from stand.metrics import score, score_online
from vivi.concepts import ConceptEngine


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def benchmark(total_n, repeats, seed_base):
    kinds = 8
    params = {"kinds": kinds, "n_inf": 6, "m": 1.0,
              "n_per_kind": total_n // kinds}
    times = []
    refits = []
    ari_final = []
    ari_online = []
    peak_memory_mib = []
    for i in range(repeats):
        X, truth = generate(seed_base + i, params)
        tracemalloc.start()
        engine = ConceptEngine(seed=i)
        start = time.perf_counter()
        for x in X:
            engine.observe(x)
        engine.consolidate()
        times.append(time.perf_counter() - start)
        refits.append(engine.n_refits)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_memory_mib.append(peak / 1024 / 1024)
        ari_final.append(score(truth, engine.ids)["ari"])
        ari_online.append(score_online(truth, engine.arrival)["ari"])
    return {"N": int(total_n), "seconds": times,
            "seconds_mean": float(np.mean(times)),
            "seconds_p95": float(np.percentile(times, 95)),
            "refits": refits, "refits_unique": len(set(refits)),
            "ari_final": ari_final, "ari_online": ari_online,
            "peak_memory_mib": peak_memory_mib,
            "peak_memory_mib_mean": float(np.mean(peak_memory_mib))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    report = {"phase": "scale", "systems": ["vivi.concepts:run_stream"],
              "results": [benchmark(n, args.repeat, 21000000) for n in (1000, 10000, 100000)]}
    path = os.path.join(ROOT, "reports/scale.json")
    json.dump(report, open(path, "w"), indent=1)
    for result in report["results"]:
        print(f"N={result['N']} mean={result['seconds_mean']:.3f}s "
              f"p95={result['seconds_p95']:.3f}s "
              f"memory={result['peak_memory_mib_mean']:.1f}MiB "
              f"final_ari={result['ari_final']} "
              f"online_ari={result['ari_online']} refits={result['refits']}")
    print("scale ->", path)


if __name__ == "__main__":
    main()
