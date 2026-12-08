"""Use the original held-out example to produce matched-volume audio and votes."""

import csv
import json
from pathlib import Path
import wave

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import benchmark as b


def wav(path, x):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(b.FS)
        f.writeframes(np.rint(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    import argparse

    pa = argparse.ArgumentParser()
    pa.add_argument("--results", type=Path, default=b.ROOT / "results" / "primary")
    pa.add_argument("--out", type=Path, default=b.ROOT / "reproduced" / "demo")
    a = pa.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = json.loads((b.ROOT / "data/manifest.json").read_text())
    summary = json.loads((a.results / "summary.json").read_text())
    ex = summary["example"]["case"]["M2"]
    j = ex["track_id"]
    start = ex["start_s"]
    duration = ex["duration_s"]
    snr = int(ex["snr_db"])
    noise = next(r for r in d["noise"] if r["noise_id"] == ex["noise_id"])
    clips, noises = b.read_audio(d)
    q, _ = b.feature(clips[j], noises, start, duration, snr, noise)
    x, _ = b.feature(clips[j], {}, start, duration, "clean", None)
    # Apply the same listening gain to the music in both clips.
    n = noises[noise["noise_id"]][: len(x)].copy()
    n -= n.mean()
    alpha = np.sqrt(
        np.mean(x * x, dtype="f8") / (np.mean(n * n, dtype="f8") * 10.0 ** (snr / 10))
    )
    raw = (x + alpha * n).astype("f4")
    assert np.allclose(q, raw * min(1, 0.99 / np.abs(raw).max()), atol=1e-6)
    scale = 0.8 / max(np.abs(raw).max(), np.abs(x).max())
    wav(
        a.out / "ECE5415_Classroom_Demo.wav",
        np.r_[raw * scale, np.zeros(b.FS, dtype="f4"), x * scale],
    )
    p = b.power(q)
    c = b.candidate_peaks(p)
    t = summary["selected"]["M2"]["threshold_db"]
    idx, _, _ = b.build_index([b.power(x - x.mean()) for x in clips], "M2", t)
    fingerprints = b.hashes(b.pick(c, "M2", t, b.local_background(c[0])))
    scores, offset, hist = b.votes(fingerprints, idx, True)
    order = b.ranking(scores, 50, positive=True)
    assert order[0] == j and scores[j] == ex["truth_score"] and abs(offset[j] - start) <= 0.04
    runner = order[1]
    label = {"true": d["music"][j]["title"], "runner": d["music"][runner]["title"]}
    stats = {
        "track_id": j,
        "truth_title": d["music"][j]["title"],
        "truth_artist": d["music"][j]["artist"],
        "original_url": d["music"][j]["source_url"],
        "track_license": d["music"][j]["license"],
        "track_license_url": d["music"][j]["license_url"],
        "noise_id": noise["noise_id"],
        "noise_source": noise["source_url"],
        "noise_archive": noise["archive_url"],
        "noise_license": noise["license"],
        "noise_license_url": noise["license_url"],
        "true_offset_s": start,
        "m2_offset_s": float(offset[j]),
        "m2_correct_votes": int(scores[j]),
        "m2_runner_up_title": label["runner"],
        "m2_runner_up_votes": int(scores[runner]),
        "noise_group": noise["group"],
        "sample_rate": b.FS,
        "playback_layout": "noisy 5 s, silence 1 s, clean 5 s; same gain for the music component",
    }
    (a.out / "demo_details.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    with (a.out / "offset_votes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "offset_seconds", "votes"])
        w.writerows(
            (a, round(bn * b.OFFSET_WIDTH * b.HOP / b.FS, 4), v)
            for (a, bn), v in sorted(hist.items())
            if a in (j, runner)
        )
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
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for which, col, kind in [
        (runner, "#8391a1", "Best incorrect track"),
        (j, "#244c76", "Correct track"),
    ]:
        pt = sorted(
            (z * b.OFFSET_WIDTH * b.HOP / b.FS, v) for (k, z), v in hist.items() if k == which
        )
        ax.vlines(
            [t for t, v in pt],
            0,
            [v for t, v in pt],
            color=col,
            label=kind,
            alpha=0.58,
            linewidth=0.9,
        )
    ax.scatter([offset[j]], [scores[j]], color="#244c76", zorder=5, s=25)
    ax.annotate(
        f"{scores[j]} votes at {offset[j]:.2f} s",
        xy=(offset[j], scores[j]),
        xytext=(offset[j] + 1.4, scores[j] * 0.83),
        arrowprops={"arrowstyle": "-", "color": "#244c76"},
        color="#244c76",
        fontweight="semibold",
    )
    ax.set_title("Offset voting on the 5 s, 0 dB audio demo", loc="left", weight="bold", pad=13)
    ax.set_xlabel("Proposed start of query in reference (s)")
    ax.set_ylabel("Matching fingerprint votes")
    ax.set_xlim(-4.9, 29.9)
    ax.set_ylim(0, scores[j] * 1.17)
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=0.21)
    fig.tight_layout()
    fig.savefig(a.out / "ECE5415_Demo_Offset_Votes.png", dpi=165)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
