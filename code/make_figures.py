"""Rebuild the paper figures from the submitted audio and prediction files."""

import csv
import json
from pathlib import Path
import wave

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from benchmark import FS, HOP, WIN, power

FIGURES = ROOT / "reproduced" / "figures"
INK = "#242424"
GRAY = "#747474"
BLUE = "#264d73"
RUST = "#a14224"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "axes.labelcolor": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    }
)


def read_json(path):
    return json.loads((ROOT / path).read_text())


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.svg", dpi=180)
    plt.close(fig)


def outcome_curves(primary, followup):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 2.38), sharey=True, layout="constrained")
    conditions = ("clean", "10", "0", "-5")
    for method, color, style, marker in (
        ("M0", GRAY, "--", "o"),
        ("M1", BLUE, "-", "s"),
        ("M2", RUST, "-", "D"),
    ):
        ax.plot(
            range(4),
            [100 * primary["snr"][c][method]["top1"] for c in conditions],
            color=color,
            linestyle=style,
            marker=marker,
            lw=1.25,
            ms=3.5,
        )
    ax.scatter(
        [2],
        [100 * followup["original_10sec_average_spectrum"]["0"]["top1"]["M0c"]],
        marker="x",
        color=GRAY,
        s=23,
        zorder=3,
    )
    ax.set_xticks(range(4), ["Clean", "+10", "0", "−5"])
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("(a) 10 s primary benchmark", loc="left", fontsize=9, fontweight="bold")
    ax.text(1.88, 45, "M0c", color=GRAY, fontsize=8)
    ax.text(1.17, 51, "M0", color=GRAY, fontsize=8)

    hard = followup["off_grid_5sec"]
    conditions = ("0", "-5", "-10")
    for method, color, marker in (("M1", BLUE, "s"), ("M2", RUST, "D")):
        bx.plot(
            range(3),
            [100 * hard[c]["top1"][method] for c in conditions],
            color=color,
            marker=marker,
            lw=1.25,
            ms=3.5,
            label=method,
        )
    scores = followup["offset_ablation_5sec_off_grid"]
    bx.plot(
        range(3),
        [100 * scores[c]["top1_without_offset"] for c in conditions],
        color=GRAY,
        marker="o",
        linestyle="--",
        lw=1.1,
        ms=3.5,
        label="M1 without offset voting",
    )
    bx.set_xticks(range(3), ["0", "−5", "−10"])
    bx.set_title(
        "(b) 5 s follow-up, off-grid starts", loc="left", fontsize=9, fontweight="bold"
    )
    bx.legend(loc="lower left", fontsize=7.3, frameon=False)
    for a in (ax, bx):
        a.set_xlabel("SNR (dB)")
        a.set_ylim(0, 104)
        a.set_yticks([0, 25, 50, 75, 100])
        a.grid(axis="y", color="#eeeeee", lw=0.5)
        a.set_axisbelow(True)
    save(fig, "accuracy")


def example():
    with wave.open(str(ROOT / "demo" / "ECE5415_Classroom_Demo.wav"), "rb") as src:
        signal = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype("f4")
    clean, noisy = signal[6 * FS :] / 32768, signal[: 5 * FS] / 32768
    p = [power(x) for x in (clean, noisy)]
    peak = max(z.max() for z in p)
    d = read_json("demo/demo_details.json")
    with (ROOT / "demo" / "offset_votes.csv").open() as src:
        rows = list(csv.DictReader(src))

    fig = plt.figure(figsize=(7.1, 2.54), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    bx = fig.add_subplot(gs[1, 0], sharex=ax, sharey=ax)
    ix = fig.add_subplot(gs[:, 1])
    for plot, plane, title in zip((ax, bx), p, ("Clean excerpt", "Same excerpt, 0 dB SNR")):
        plane_db = 10 * np.log10(plane.T / peak + 1e-12)
        plot.imshow(
            plane_db,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
            vmin=-52,
            vmax=0,
            extent=(0, len(plane) * HOP / FS, 0, FS / 2000),
        )
        plot.set_ylim(0, 4.5)
        plot.set_yticks([0, 2, 4])
        plot.set_ylabel("kHz")
        plot.set_title(title, loc="left", fontsize=8, fontweight="bold")
    ax.tick_params(labelbottom=False)
    bx.set_xlabel("Time in excerpt (s)")
    for is_correct, color, label in (
        (False, "#929292", "Strongest incorrect"),
        (True, BLUE, "Correct recording"),
    ):
        shown = [r for r in rows if (int(r["track_id"]) == d["track_id"]) == is_correct]
        ix.vlines(
            [float(r["offset_seconds"]) for r in shown],
            0,
            [int(r["votes"]) for r in shown],
            label=label,
            lw=0.95,
            color=color,
        )
    t = d["m2_offset_s"]
    votes = d["m2_correct_votes"]
    ix.scatter([t], [votes], color=BLUE, s=13, zorder=5)
    ix.annotate(
        f"{votes} votes at {t:.2f} s",
        (t, votes),
        xytext=(12.0, 104.0),
        color=BLUE,
        arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 0.65},
        fontsize=8.2,
    )
    ix.set(xlim=(-4.5, 29), ylim=(0, 125), xlabel="Proposed crop start (s)", ylabel="Votes")
    ix.legend(frameon=False, fontsize=7.2, loc="upper left")
    save(fig, "offset_example")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    outcome_curves(
        read_json("results/primary/summary.json"),
        read_json("results/followup/review_summary.json"),
    )
    example()
