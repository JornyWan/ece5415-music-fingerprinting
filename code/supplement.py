"""Summarize off-grid comparisons; create an evidence figure for the talk."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def crossed(rows):
    names = sorted({x["noise"] for x in rows})
    delta = np.zeros((20, len(names)))
    count = delta.copy()
    for a in rows:
        j = int(a["track"])
        v = names.index(a["noise"])
        delta[j, v] += (a["M2"] == "1") - (a["M1"] == "1")
        count[j, v] += 1
    assert np.all(count == 2)
    delta /= count
    rng = np.random.default_rng(541510)
    ts = rng.integers(20, size=(20000, 20))
    ns = rng.integers(len(names), size=(20000, len(names)))
    est = delta[ts[:, :, None], ns[:, None, :]].mean(axis=(1, 2))
    return {
        "delta": float(delta.mean()),
        "lo95": float(np.quantile(est, 0.025)),
        "hi95": float(np.quantile(est, 0.975)),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("results", type=Path)
    a.add_argument("out", type=Path)
    x = a.parse_args()
    s = json.loads((x.results / "stress_summary.json").read_text())
    ab = json.loads((x.results / "offset_ablation.json").read_text())
    with (x.results / "stress_predictions.csv").open() as f:
        r = list(csv.DictReader(f))
    cond = ["0", "-5", "-10"]
    c = {
        k: crossed([q for q in r if q["alignment"] == "off-grid" and q["snr"] == k])
        for k in cond
    }
    summary = {
        "off_grid_5sec": s["off-grid"],
        "aligned_5sec": s["aligned"],
        "original_10sec_average_spectrum": s["original"],
        "offset_ablation_5sec_off_grid": ab,
        "paired_track_and_noise_bootstrap": c,
    }
    (x.results / "review_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#17212B",
            "axes.labelcolor": "#17212B",
            "figure.facecolor": "white",
        }
    )
    f, ax = plt.subplots(figsize=(10.2, 5.0))
    u = s["off-grid"]
    for clr, sty, m, lab in [
        ("#818a94", "--", "M0", "Mean power spectra"),
        ("#6862a3", "-.", "M0c", "Compressed spectra"),
        ("#305a87", "-", "M1", "Fixed peaks + offset votes"),
        ("#b74632", "-", "M2", "Adaptive peaks + offset votes"),
    ]:
        ax.plot(
            range(3),
            [100 * u[k]["top1"][m] for k in cond],
            label=lab,
            color=clr,
            linestyle=sty,
            marker="o",
            ms=5,
            lw=2.4,
        )
    ax.plot(
        range(3),
        [100 * ab[k]["top1_without_offset"] for k in cond],
        color="#4c7e76",
        linestyle=":",
        marker="s",
        ms=5,
        lw=2.4,
        label="Fixed peaks, no offset votes",
    )
    ax.set_xticks(range(3), ["0", "−5", "−10"])
    ax.set_xlim(-0.09, 2.20)
    ax.set_ylim(0, 106)
    ax.set_xlabel("Signal-to-noise ratio (dB)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.53), frameon=False, fontsize=10.5)
    for m in ("M2", "M1"):
        v = 100 * u["-10"]["top1"][m]
        ax.annotate(
            f"{v:.1f}%",
            (2, u["-10"]["top1"][m] * 100),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color={"M1": "#305a87", "M2": "#b74632"}[m],
        )
    f.text(
        0.099,
        0.958,
        "Adaptive peaks help most in the harder noise test",
        size=15,
        weight="bold",
    )
    f.text(
        0.099,
        0.902,
        "5 s queries with off-grid starts. 50 tracks, 40 source excerpts × 12 noises per SNR.",
        size=10,
        color="#526375",
    )
    f.subplots_adjust(left=0.10, right=0.700, top=0.84, bottom=0.14)
    f.savefig(x.out / "ECE5415_Stress_Test.png", dpi=175)
    print(json.dumps(c))


if __name__ == "__main__":
    main()
