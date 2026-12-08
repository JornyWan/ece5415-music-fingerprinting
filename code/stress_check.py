"""Compare on-grid and off-grid crops using the frozen thresholds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

import benchmark as b

STATE = None
LABELS = ("M0", "M0c", "M1", "M2")
CONDS = (0, -5, -10)
SEED = 54151202


def spectrum_index(refs, length, compress):
    t = (length * b.FS - b.WIN) // b.HOP + 1
    all_windows = []
    for p in refs:
        r = np.concatenate((np.zeros((1, p.shape[1])), np.cumsum(p, axis=0, dtype=np.float64)))
        starts = np.arange(0, len(p) - t + 1, 5)
        avg = (r[starts + t] - r[starts]) / t
        if compress:
            avg = np.maximum(avg, 0) ** 0.25
        all_windows.append(b.normalized(avg).astype(np.float32))
    return np.stack(all_windows)


def rank(s, j, fp=False):
    order = b.ranking(s, 50, positive=fp)
    return order.index(j) + 1 if j in order else 0


def work(task):
    j, take, d, start, noiseid, snr, alignment = task
    refs, noises, si, idx, thresholds = STATE
    x = refs[j][start : start + d * b.FS].copy()
    x -= x.mean()
    if noiseid:
        v = noises[noiseid][: len(x)].copy()
        v -= v.mean()
        x, actual = b.mix(x, v, snr)
        assert abs(actual - snr) < 1e-4
    p = b.power(x)
    avg = p.mean(axis=0)
    out = {
        "track": j,
        "take": take,
        "snr": snr if noiseid else "clean",
        "noise": noiseid,
        "duration": d,
        "start_sample": start,
        "alignment": alignment,
    }
    for label, vec in [("M0", avg), ("M0c", avg**0.25)]:
        out[label] = rank(np.max(si[d, label] @ b.normalized(vec), axis=1), j)
    if alignment in ("aligned", "off-grid"):
        c = b.candidate_peaks(p)
        for m in ("M1", "M2"):
            q = b.pick(c, m, thresholds[m], b.local_background(c[0]) if m == "M2" else None)
            v, offset, _ = b.votes(b.hashes(q), idx[m])
            out[m] = rank(v, j, True)
            out[m + "_offset_error_ms"] = (
                round(abs(offset[j] - start / b.FS) * 1000, 3) if out[m] == 1 else ""
            )
    return out


def bootstrap(rows, a, b):
    ds = []
    for j in range(20):
        rr = [x for x in rows if x["track"] == j]
        ds.append(np.mean([(x[a] == 1) - (x[b] == 1) for x in rr]))
    x = np.asarray(ds, dtype=float)
    rng = np.random.default_rng(219)
    dist = x[rng.integers(0, 20, size=(10000, 20))].mean(axis=1)
    return [float(x.mean()), *[float(x) for x in np.quantile(dist, [0.025, 0.975])]]


def main():
    global STATE
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("stress_results"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--config", type=Path, default=b.ROOT / "results" / "primary" / "config.json")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config.read_text())
    m = json.loads((b.ROOT / "data/manifest.json").read_text())
    music, noise = b.read_audio(m)
    ref = [b.power(x - x.mean()) for x in music]
    si = {(d, k): spectrum_index(ref, d, k == "M0c") for d in (5, 10) for k in ("M0", "M0c")}
    t = {k: cfg["selected"][k]["threshold_db"] for k in ("M1", "M2")}
    idx = {k: b.build_index(ref, k, t[k])[0] for k in t}
    STATE = (music, noise, si, idx, t)
    rng = np.random.default_rng(SEED)
    held = [x for x in b.design(m) if x[0] == "test" and x[4] == 10 and x[5] == "clean"]
    noises = [x["noise_id"] for x in m["noise"] if x["split"] == "test"]
    tasks = []
    for _, j, take, base, _, _, _ in held:
        # Shift the second crop by less than one hop inside the same held-out region.
        offhop = int(rng.integers(0, 5 * b.FS // b.HOP)) * b.HOP
        jitter = int(rng.integers(1, b.HOP))
        start = base * b.FS + offhop
        for name, at in [("aligned", start), ("off-grid", start + jitter)]:
            assert at + 5 * b.FS <= (base + 10) * b.FS
            tasks.append((j, take, 5, at, "", 0, name))
            for snr in CONDS:
                for v in noises:
                    tasks.append((j, take, 5, at, v, snr, name))
        # Reuse the primary 10 s crops for the compressed baseline.
        tasks.append((j, take, 10, base * b.FS, "", 0, "original"))
        for v in noises:
            tasks.append((j, take, 10, base * b.FS, v, 0, "original"))
    print(f"{len(tasks)} queries, frozen {t}", flush=True)
    ctx = (
        ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork"))
        if a.workers > 1
        else nullcontext()
    )
    with ctx as pool:
        it = pool.map(work, tasks, chunksize=8) if pool else map(work, tasks)
        rows = []
        for i, x in enumerate(it, 1):
            rows.append(x)
            if i % 500 == 0:
                print(i, flush=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (a.out / "stress_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)
    answer = {}
    for alignment in ("aligned", "off-grid", "original"):
        z = {}
        for snr in ("clean", *CONDS):
            rr = [x for x in rows if x["alignment"] == alignment and x["snr"] == snr]
            if not rr:
                continue
            scores = {k: float(np.mean([x[k] == 1 for x in rr])) for k in LABELS if k in rr[0]}
            more = {}
            for key in ("M1", "M2"):
                if key not in scores:
                    continue
                errs = [x[key + "_offset_error_ms"] for x in rr if x[key] == 1]
                more[key] = {
                    "correct": len(errs),
                    "within_40ms": int(sum(e <= 40 for e in errs)),
                }
            z[str(snr)] = {"n": len(rr), "top1": scores, "offset": more}
            if "M2" in scores:
                z[str(snr)]["M2-M1_bootstrap_tracks"] = bootstrap(rr, "M2", "M1")
        answer[alignment] = z
    (a.out / "stress_summary.json").write_text(json.dumps(answer, indent=2) + "\n")
    print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main()
