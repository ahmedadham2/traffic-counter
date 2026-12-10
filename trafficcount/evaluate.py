"""Score the counter against synthetic ground truth over several seeds.
Usage: python -m trafficcount.evaluate --seeds 1 2 3 4 5
"""
import argparse
import json
from . import synth
from .pipeline import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--frames", type=int, default=600)
    p.add_argument("--json-out")
    a = p.parse_args()
    rows, tot_t, tot_c, tot_abs = [], 0, 0, 0
    for s in a.seeds:
        r = run(synth.generate(a.frames, s), synth.H // 2)
        t, c = r["ground_truth"], r["counts"]
        err = abs(t["down"] - c["down"]) + abs(t["up"] - c["up"])
        tot_t += t["down"] + t["up"]
        tot_c += c["down"] + c["up"]
        tot_abs += err
        rows.append({"seed": s, "truth": t, "counted": c, "abs_error": err})
        print(f"seed {s}: truth {t} counted {c} abs_error {err}")
    res = {"runs": rows, "total_truth": tot_t, "total_counted": tot_c,
           "total_abs_error": tot_abs,
           "count_accuracy_pct": round(100 * (1 - tot_abs / tot_t), 1)}
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=2))
    if a.json_out:
        json.dump(res, open(a.json_out, "w"), indent=2)


if __name__ == "__main__":
    main()
