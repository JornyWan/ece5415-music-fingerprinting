"""Summarize the paired evaluation; create reproducible figures and a demo."""
import argparse
import csv
import json
import math
from pathlib import Path
import wave

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from benchmark import (
    ROOT,
    FS,
    HOP,
    power,
    feature,
    load,
    read_audio,
    candidate_peaks,
    local_background,
    pick,
    build_index,
    votes,
    hashes,
    ranking,
)
from collections import defaultdict

PALETTE = ["#68727f", "#305a87", "#b74632"]
NAME = {"M0": "Avg. spectrum", "M1": "Fixed peaks", "M2": "Adaptive peaks"}
CONDS = ["clean", "10", "0", "-5"]
M = list(NAME)
G = ["engine", "alert", "human_voice"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#1b2936",
        "text.color": "#1b2936",
        "axes.titleweight": "semibold",
        "figure.dpi": 130,
    }
)


def csvdata(p):
    out = []
    with p.open() as f:
        for r in csv.DictReader(f):
            for k in [
                "track_id",
                "take",
                "start_s",
                "duration_s",
                "catalog",
                "rank",
                "top1",
                "top3",
                "fingerprints",
                "peaks",
            ]:
                r[k] = int(r[k])
            for k in ["query_ms", "predicted_score", "truth_score"]:
                r[k] = float(r[k])
            out.append(r)
    return out


def choose(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def stats(rows):
    return {
        m: dict(
            n=len(rr),
            top1=float(np.mean([r["top1"] for r in rr])),
            top3=float(np.mean([r["top3"] for r in rr])),
            ms=float(np.median([r["query_ms"] for r in rr])),
            peaks_s=float(np.mean([r["peaks"] / r["duration_s"] for r in rr])),
            abstain=int(sum(r["predicted_id"] == "" for r in rr)),
        )
        for m in M
        if (rr := choose(rows, method=m))
    }


def grouped_delta(rows, a, b):
    by = defaultdict(dict)
    for r in rows:
        by[r["track_id"], r["take"], r["noise_id"]][r["method"]] = r["top1"]
    ids = sorted({k[0] for k in by})
    per = np.array([np.mean([x[a] - x[b] for k, x in by.items() if k[0] == i]) for i in ids])
    rng = np.random.default_rng(20261201)
    bs = per[rng.integers(len(per), size=(10000, len(per)))].mean(1)
    return dict(
        mean=float(per.mean()),
        lo=float(np.quantile(bs, 0.025)),
        hi=float(np.quantile(bs, 0.975)),
        n_tracks=len(per),
    )


def to_wav(path, x):
    xx = np.rint(np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(FS)
        f.writeframes(xx.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "reproduced" / "primary")
    a = ap.parse_args()
    res = a.results
    r = csvdata(res / "predictions.csv")
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    conf = json.loads((res / "config.json").read_text())
    summary = {}
    fdir = res / "figures"
    fdir.mkdir(exist_ok=True)
    summary["n_manifest"] = {"tracks": len(manifest["music"]), "noise": len(manifest["noise"])}
    summary["snr"] = {q: stats(choose(r, duration_s=10, snr_db=q, catalog=50)) for q in CONDS}
    summary["duration"] = {
        str(q): stats(choose(r, duration_s=q, snr_db="0", catalog=50)) for q in [3, 5, 10]
    }
    summary["noise"] = {
        q: stats(choose(r, noise_group=q, duration_s=10, snr_db="0", catalog=50)) for q in G
    }
    summary["catalog"] = {
        str(q): stats(choose(r, catalog=q, duration_s=10, snr_db="0")) for q in [20, 30, 50]
    }
    primary = choose(r, duration_s=10, snr_db="0", catalog=50)
    summary["delta"] = {
        a + "-" + b: grouped_delta(primary, a, b)
        for a, b in [("M2", "M1"), ("M2", "M0"), ("M1", "M0")]
    }
    summary["delta_m5_M2-M1"] = grouped_delta(
        choose(r, duration_s=10, snr_db="-5", catalog=50), "M2", "M1"
    )
    summary["selected"] = conf["selected"]
    summary["noisy_condition_matrix"] = {
        q: {str(d): stats(choose(r, duration_s=d, snr_db=q, catalog=50)) for d in [3, 5, 10]}
        for q in CONDS
    }
    summary["analysis_counts"] = {
        "test_rows": len(r),
        "original_test_excerpts": len({(x["track_id"], x["take"]) for x in r}),
        "noisy_audio_versions": len(
            {
                (x["track_id"], x["take"], x["noise_id"], x["duration_s"], x["snr_db"])
                for x in r
                if x["snr_db"] != "clean"
            }
        ),
    }
    assert len(r) == 39960 and summary["analysis_counts"]["original_test_excerpts"] == 40
    assert all(
        summary["snr"][k][m]["n"] == (40 if k == "clean" else 480) for k in CONDS for m in M
    )

    def curves(ax, bins, d, key):
        for i, m in enumerate(M):
            ax.plot(
                range(len(bins)),
                [100 * d[b][m][key] for b in bins],
                marker=["o", "s", "D"][i],
                lw=2.25,
                ms=5,
                color=PALETTE[i],
                label=m + " " + NAME[m],
            )
        ax.set_xticks(
            range(len(bins)), [{"clean": "Clean", "10": "+10"}.get(b, b) for b in bins]
        )
        ax.set_ylim(0, 105)
        ax.set_ylabel("Top-1 accuracy (%)")
        ax.grid(axis="y", alpha=0.22)

    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    curves(ax, CONDS, summary["snr"], "top1")
    ax.set_xlabel("SNR (dB)")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fdir / "snr.png", dpi=180)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.05), sharey=True)
    for ax, d, bins, label in zip(
        axs,
        [summary["duration"], summary["catalog"]],
        [["3", "5", "10"], ["20", "30", "50"]],
        ["Query duration (s)", "Catalog size (tracks)"],
    ):
        for i, m in enumerate(M):
            ax.plot(
                list(map(int, bins)),
                [100 * d[b][m]["top1"] for b in bins],
                color=PALETTE[i],
                marker=["o", "s", "D"][i],
                lw=2,
                label=m,
            )
        ax.set_xticks(list(map(int, bins)))
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=0.22)
        ax.set_ylim(0, 105)
    axs[0].set_ylabel("Top-1 accuracy (%)")
    axs[1].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(fdir / "duration_catalog.png", dpi=175)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    xx = np.arange(3)
    for i, m in enumerate(M):
        ax.bar(
            xx + (i - 1) * 0.23,
            [100 * summary["noise"][v][m]["top1"] for v in G],
            width=0.21,
            color=PALETTE[i],
            label=m,
        )
    ax.set_xticks(xx, ["Engine", "Alert signals", "Human voice"])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(ncol=3, frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(fdir / "noise.png", dpi=175)
    plt.close(fig)

    # Pick a 5 s demo with a clear offset vote.
    tri = defaultdict(dict)
    for row in choose(r, duration_s=5, snr_db="0", catalog=50):
        tri[row["track_id"], row["take"], row["noise_id"]][row["method"]] = row
    cases = [
        d
        for d in tri.values()
        if d["M2"]["top1"]
        and not d["M0"]["top1"]
        and abs(float(d["M2"]["truth_offset_s"]) - d["M2"]["start_s"]) <= 0.04
        and d["M2"]["start_s"] > 0
    ]
    if not cases:
        cases = [
            d
            for d in tri.values()
            if d["M2"]["top1"]
            and abs(float(d["M2"]["truth_offset_s"]) - d["M2"]["start_s"]) <= 0.04
        ]
    d = max(
        cases or list(tri.values()),
        key=lambda a: sum(a[m]["top1"] for m in ("M1", "M2")) * 0.5
        + min(a["M2"]["truth_score"], 15) / 15,
    )
    ex = d["M2"]
    j = ex["track_id"]
    noise_entry = next(o for o in manifest["noise"] if o["noise_id"] == ex["noise_id"])
    x = load(ROOT / "data" / manifest["music"][j]["file"])
    v = load(ROOT / "data" / noise_entry["file"])
    q, _ = feature(x, {ex["noise_id"]: v}, ex["start_s"], 5, 0, noise_entry)
    clean, _ = feature(x, {}, ex["start_s"], 5, "clean", None)
    demo = res / "demo"
    demo.mkdir(exist_ok=True)
    to_wav(demo / "01_noisy_query.wav", q * np.float32(0.8 / max(np.max(np.abs(q)), 1e-9)))
    to_wav(
        demo / "02_clean_excerpt.wav",
        clean * np.float32(0.8 / max(np.max(np.abs(clean)), 1e-9)),
    )
    summary["example"] = {
        "case": d,
        "truth": manifest["music"][j],
        "predicted": {
            m: (manifest["music"][int(d[m]["predicted_id"])] if d[m]["predicted_id"] else None)
            for m in M
        },
    }
    p1 = power(clean)
    p2 = power(q)
    lo, hi = -53, 0
    fig, axs = plt.subplots(2, 1, figsize=(7.35, 3.95), sharex=True)
    scale = max(p1.max(), p2.max())
    for ax, p, label in zip(
        axs, [p1, p2], ["Clean excerpt", "Query mixed with NYC audio at 0 dB"]
    ):
        ax.imshow(
            10 * np.log10(p.T / scale + 1e-12),
            origin="lower",
            aspect="auto",
            extent=(0, len(p) * HOP / FS, 0, 8000),
            vmin=lo,
            vmax=hi,
            cmap="magma",
        )
        ax.set_ylim(0, 4500)
        ax.set_ylabel("Hz")
        ax.set_title(label, loc="left", fontsize=10, pad=4)
    axs[1].set_xlabel("Time within excerpt (s)")
    fig.tight_layout()
    fig.savefig(fdir / "example_spectrogram.png", dpi=150)
    plt.close(fig)
    pair = defaultdict(dict)
    for row in primary:
        pair[row["track_id"], row["take"], row["noise_id"]][row["method"]] = row["top1"]
    summary["pair_outcomes"] = {
        ("both" if a and b else "M1_only" if a else "M2_only" if b else "neither"): int(
            sum((d["M1"], d["M2"]) == (a, b) for d in pair.values())
        )
        for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]
    }
    (res / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in [
                    "snr",
                    "duration",
                    "catalog",
                    "delta",
                    "pair_outcomes",
                    "analysis_counts",
                ]
            },
            indent=None,
        )
    )


if __name__ == "__main__":
    main()
