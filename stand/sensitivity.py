"""Чувствительность двух критических констант на dev_v2."""
from __future__ import annotations

import json
import os
import argparse

from stand.metrics import score, score_online
from stand.worlds import generate
from vivi.concepts import ConceptEngine


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_variant(cfg, scale_factor=1.0, confidence=1.0, seeds=6):
    spec = cfg["dev_v2"]
    out = {}
    for world, params in spec["worlds"].items():
        rows = {"final": [], "online": []}
        for i in range(seeds):
            X, truth = generate(spec["seed_base"] + i, params)
            engine = ConceptEngine(
                seed=i,
                scale_free_factor=cfg["thresholds"]["scale_free_count_factor"] * scale_factor,
                online_confidence=confidence,
                online_quantile_offset=cfg["thresholds"]["online_quantile_offset"])
            for x in X:
                engine.observe(x)
            engine.consolidate()
            rows["final"].append(score(truth, engine.ids))
            rows["online"].append(score_online(truth, engine.arrival))
        out[world] = {
            mode: {
                "ok_share": sum(r["strict"] for r in values) / len(values),
                "kind_recall": sum(r["kind_recall"] for r in values) / len(values),
            }
            for mode, values in rows.items()
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--worlds", default="",
                        help="comma-separated dev_v2 world names; default all")
    args = parser.parse_args()
    cfg = json.load(open(os.path.join(ROOT, "configs/worlds.json")))
    variants = {
        "scale_minus50": (0.5, 1.0),
        "baseline": (1.0, 1.0),
        "scale_plus50": (1.5, 1.0),
        "confidence_minus50": (1.0, 0.5),
        "confidence_plus50": (1.0, 1.5),
    }
    if args.worlds:
        selected = set(args.worlds.split(","))
        cfg = dict(cfg)
        cfg["dev_v2"] = dict(cfg["dev_v2"])
        cfg["dev_v2"]["worlds"] = {k: v for k, v in cfg["dev_v2"]["worlds"].items()
                                   if k in selected}
    report = {name: run_variant(cfg, sf, cf, args.seeds)
              for name, (sf, cf) in variants.items()}
    path = os.path.join(ROOT, "reports/sensitivity.json")
    json.dump(report, open(path, "w"), indent=1)
    print("sensitivity ->", path)


if __name__ == "__main__":
    main()
