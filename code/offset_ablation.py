"""Run M1 without requiring agreement on the crop start."""

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

import benchmark as b

state = None


def evaluate(r):
    music, noise, idx = state
    j, start = int(r["track"]), int(r["start_sample"])
    x = music[j][start : start + 5 * b.FS].copy()
    x -= x.mean()
    v = noise[r["noise"]][: len(x)].copy()
    v -= v.mean()
    q, _ = b.mix(x, v, int(r["snr"]))
    h = b.hashes(b.pick(b.candidate_peaks(b.power(q)), "M1", 40))
    # Count one hit per query fingerprint and track, regardless of offset.
    scores = np.zeros(50, dtype=np.int32)
    for key, _ in h:
        if key in idx:
            scores[idx[key]] += 1
    out = b.ranking(scores, 50, positive=True)
    return dict(
        track=j,
        take=int(r["take"]),
        noise=r["noise"],
        snr=r["snr"],
        top1_without_offset=int(bool(out) and out[0] == j),
        top1_with_offset=int(int(r["M1"]) == 1),
    )


def main():
    import argparse

    global state
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    inputs = [
        r
        for r in csv.DictReader(a.input.open())
        if r["alignment"] == "off-grid" and r["snr"] in ("0", "-5", "-10")
    ]
    m = json.loads((b.ROOT / "data/manifest.json").read_text())
    music, noise = b.read_audio(m)
    ref = [b.power(x - x.mean()) for x in music]
    index, _, _ = b.build_index(ref, "M1", 40)
    ids = {k: np.unique(v[:, 0]) for k, v in index.items()}
    state = (music, noise, ids)
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as p:
            rows = list(p.map(evaluate, inputs, chunksize=8))
    else:
        rows = list(map(evaluate, inputs))
    with a.input.with_name("offset_ablation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for k in ("0", "-5", "-10"):
        sub = [r for r in rows if r["snr"] == k]
        summary[k] = {
            "n": len(sub),
            **{
                l: float(np.mean([r[l] for r in sub]))
                for l in ("top1_with_offset", "top1_without_offset")
            },
        }
    a.input.with_name("offset_ablation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
