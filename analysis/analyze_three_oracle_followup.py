#!/usr/bin/env python3
"""Reproduce the three-oracle follow-up analyses from archived per-video JSONs (zero GPU needed):
1. Modern open-world detector (OWLv2) on new MOSE (n=120; n=117 O4-seeded)
2. Complete DAVIS-2017 (n=30, 61 objects) three-oracle Track-F1 + O_sel + per-object Top-20
3. Out-of-sample label-free track selection (tuned on DETR capped MOSE, evaluated out-of-sample
   on DETR new MOSE, OWLv2 new MOSE, and DAVIS-2017).

Uses 20,000-resample paired percentile bootstrap (seed=0) and two-sided Wilcoxon signed-rank tests.
"""
import glob
import json
import math
import os
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parent.parent
FUP = REPO / "results" / "three_oracle_followup"
PREREG = REPO / "results" / "prereg" / "kaggle"


def paired_stats(a, b, seed=0, n_boot=20000):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(d != 0) else 1.0
    return {
        "n": len(d),
        "diff": round(float(d.mean()), 2),
        "ci_lo": round(float(lo), 2),
        "ci_hi": round(float(hi), 2),
        "p": p,
    }


def load_glob(patterns):
    pv, skipped = {}, {}
    for pat in patterns:
        for path in sorted(glob.glob(str(pat))):
            d = json.load(open(path))
            pv.update(d.get("per_video", {}))
            skipped.update(d.get("skipped", {}))
    return pv, skipped


def arm_metrics(arm_dict, n_objects):
    jf = arm_dict["jf"] * 100.0
    top20 = arm_dict.get("jf_nonoverlap_top20", np.nan) * 100.0
    p = arm_dict["precision"] * 100.0
    r = arm_dict["recall"] * 100.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    nc = arm_dict["n_committed"]
    hits = int(round(arm_dict["recall"] * n_objects))
    k_sel = min(nc, n_objects)
    if k_sel > 0 and n_objects > 0:
        p_sel = (hits / k_sel) * 100.0
        r_sel = (hits / n_objects) * 100.0
        f1_sel = (2.0 * p_sel * r_sel / (p_sel + r_sel)) if (p_sel + r_sel) > 0 else 0.0
    else:
        f1_sel = 0.0
    return {"jf": jf, "top20": top20, "p": p, "r": r, "f1": f1, "nc": nc, "f1_sel": f1_sel}


def summarize_arm(pv, arm_key, vids):
    out = {k: [] for k in ["jf", "top20", "p", "r", "f1", "nc", "f1_sel"]}
    for v in vids:
        if v not in pv:
            for k in out:
                out[k].append(0.0)
            continue
        m = arm_metrics(pv[v][arm_key], pv[v]["n_objects"])
        for k in out:
            out[k].append(m[k])
    return {k: np.array(val) for k, val in out.items()}


def eval_tracks_subset(tracks, n_objects):
    if not tracks or n_objects == 0:
        return {"jf": 0.0, "p": 0.0, "r": 0.0, "f1": 0.0, "nc": 0}
    J = np.array([t["j_row"] for t in tracks], dtype=float)
    F = np.array([t["f_row"] for t in tracks], dtype=float)
    rows, cols = linear_sum_assignment(-J)
    per_gt = np.zeros(n_objects)
    hits = 0
    for r, c in zip(rows, cols):
        per_gt[c] = (J[r, c] + F[r, c]) / 2.0
        hits += int(J[r, c] > 0.5)
    p = (hits / len(tracks)) * 100.0
    rec = (hits / n_objects) * 100.0
    f1 = (2.0 * p * rec / (p + rec)) if (p + rec) > 0 else 0.0
    return {"jf": float(per_gt.mean() * 100.0), "p": p, "r": rec, "f1": f1, "nc": len(tracks)}


def run_selector(dpv, select_fn, fallback_key="mean_area"):
    out = {k: [] for k in ["jf", "p", "r", "f1", "nc"]}
    for v in sorted(dpv):
        ts = dpv[v]["tracks_qrd"]
        chosen = select_fn(ts)
        if not chosen and ts:
            chosen = [max(ts, key=lambda x: x[fallback_key])]
        m = eval_tracks_subset(chosen, dpv[v]["n_objects"])
        for k in out:
            out[k].append(m[k])
    return {k: np.array(val) for k, val in out.items()}


def featurize(ts):
    areas = np.array([t["mean_area"] for t in ts])
    max_a = max(areas.max(), 1e-6)
    return np.array([
        [math.log(t["mean_area"] + 1e-4), t["mean_area"] / max_a, t["persistence"], t["q"],
         1.0 if t["origin"] == "f0" else 0.0, len(ts) / 20.0]
        for t in ts
    ], dtype=float)


def main():
    owl_qrd, _ = load_glob([FUP / "owlv2_mose_qrd_*.json"])
    owl_o4b1, _ = load_glob([FUP / "owlv2_mose_o4b1_*.json"])
    owl_o4b3, _ = load_glob([FUP / "owlv2_mose_o4b3_*.json"])
    mose_o1, _ = load_glob([PREREG / "dovos-r1-oracles" / "mose_o1_*.json"])
    v120 = sorted(owl_qrd)
    v117 = sorted(set(owl_qrd) & set(owl_o4b1) & set(owl_o4b3) & set(mose_o1))

    print(f"=== 1. OWLv2 on new MOSE (n={len(v120)}; O4-seeded n={len(v117)}) ===")
    for lbl, pv, k, vs in [
        ("Frame-0", owl_qrd, "frame0", v120), ("QRD", owl_qrd, "qrd", v120),
        ("O1", mose_o1, "o1", v120), ("O4-1 (seeded)", owl_o4b1, "o4", v117),
        ("O4-3 (seeded)", owl_o4b3, "o4", v117),
    ]:
        s = summarize_arm(pv, k, vs)
        print(f"  {lbl:15s}: JF={s['jf'].mean():5.2f} Top20={s['top20'].mean():5.2f} P={s['p'].mean():5.2f} R={s['r'].mean():5.2f} F1={s['f1'].mean():5.2f} F1+Osel={s['f1_sel'].mean():5.2f} n={s['nc'].mean():.2f}")

    dv_qrd, _ = load_glob([FUP / "davis_qrd_*.json"])
    dv_o1, _ = load_glob([FUP / "davis_o1_*.json"])
    dv_o4, _ = load_glob([FUP / "davis_o4b1_*.json"])
    dv_v = sorted(dv_qrd)
    print(f"\n=== 2. DAVIS-2017 Three-Oracle (n={len(dv_v)}) ===")
    for lbl, pv, k in [("Frame-0", dv_qrd, "frame0"), ("QRD", dv_qrd, "qrd"), ("O1", dv_o1, "o1"), ("O4-1", dv_o4, "o4")]:
        s = summarize_arm(pv, k, dv_v)
        print(f"  {lbl:15s}: JF={s['jf'].mean():5.2f} Top20={s['top20'].mean():5.2f} P={s['p'].mean():5.2f} R={s['r'].mean():5.2f} F1={s['f1'].mean():5.2f} F1+Osel={s['f1_sel'].mean():5.2f} n={s['nc'].mean():.2f}")

    sel_cap, _ = load_glob([FUP / "sel_capped_*.json"])
    sel_new, _ = load_glob([FUP / "sel_new_*.json"])
    print(f"\n=== 3. Out-of-Sample Label-Free Track Selection (tuned on DETR capped n={len(sel_cap)}) ===")
    X_tr = np.vstack([featurize(r["tracks_qrd"]) for r in sel_cap.values() if r["tracks_qrd"]])
    y_tr = np.concatenate([np.array([1 if (t["j_row"] and max(t["j_row"]) > 0.5) else 0 for t in r["tracks_qrd"]]) for r in sel_cap.values() if r["tracks_qrd"]])
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    Xn = (X_tr - mu) / sd
    w = minimize(lambda w: np.mean(np.logaddexp(0, Xn @ w[:-1] + w[-1]) - y_tr * (Xn @ w[:-1] + w[-1])) + 0.01 * np.sum(w[:-1] ** 2), np.zeros(Xn.shape[1] + 1), method="BFGS").x
    lr_p = lambda ts: 1.0 / (1.0 + np.exp(-np.clip(((featurize(ts) - mu) / sd) @ w[:-1] + w[-1], -30, 30)))

    best_a = max([0.002, 0.003, 0.005, 0.008, 0.010, 0.015, 0.020], key=lambda a: run_selector(sel_cap, lambda ts, a=a: [t for t in ts if t["mean_area"] >= a])["f1"].mean())
    best_th = max(np.linspace(0.10, 0.55, 19), key=lambda th: run_selector(sel_cap, lambda ts, th=th: [t for t, p in zip(ts, lr_p(ts)) if p >= th] or [ts[int(np.argmax(lr_p(ts)))]])["f1"].mean())
    print(f"  Frozen rules: area >= {best_a:.3f} | LogReg p >= {best_th:.3f}")

    for name, dpv in [("DETR new MOSE", sel_new), ("OWLv2 new MOSE", owl_qrd), ("DAVIS-2017", dv_qrd)]:
        base = run_selector(dpv, lambda ts: ts, "q")
        osel = summarize_arm(dpv, "qrd", sorted(dpv))["f1_sel"].mean()
        gap = osel - base["f1"].mean()
        print(f"  [{name}, n={len(dpv)}] Unpruned F1={base['f1'].mean():.2f}% | QRD+Osel={osel:.2f}% (gap=+{gap:.2f} pp)")
        for rname, fn, fb in [
            ("q(T) >= 5.0", lambda ts: [t for t in ts if t["q"] >= 5.0], "q"),
            (f"Area >= {best_a:.3f}", lambda ts: [t for t in ts if t["mean_area"] >= best_a], "mean_area"),
            (f"LogReg >= {best_th:.3f}", lambda ts: [t for t, p in zip(ts, lr_p(ts)) if p >= best_th] or ([ts[int(np.argmax(lr_p(ts)))]] if ts else []), "mean_area"),
        ]:
            res = run_selector(dpv, fn, fb)
            st = paired_stats(res["f1"], base["f1"])
            print(f"    {rname:18s}: F1={res['f1'].mean():5.2f}% ({st['diff']:+6.2f} [{st['ci_lo']:+5.2f},{st['ci_hi']:+5.2f}] p={st['p']:.2g}, {100*st['diff']/gap:4.1f}% gap) | JF={res['jf'].mean():5.2f}%")


if __name__ == "__main__":
    main()
