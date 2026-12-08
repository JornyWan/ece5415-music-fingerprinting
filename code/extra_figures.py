"""Render the additional figures from the submitted inputs and predictions."""

from collections import Counter, defaultdict
import csv

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from make_figures import BLUE, RUST, FIGURES, INK, ROOT, read_json, save
from benchmark import FS, WIN, HOP, candidate_peaks, feature, load, local_background, mix, pick, power


def read_rows(file):
    with (ROOT / file).open() as stream:
        return list(csv.DictReader(stream))


def show_spectrum(ax, p, peak, duration=5, levels=(-52, 0), cmap="magma"):
    low, high = levels
    db = 10 * np.log10(p.T / peak + 1e-12)
    im = ax.imshow(db, origin="lower", aspect="auto", interpolation="nearest", cmap=cmap,
                   extent=(0, len(p) * HOP / FS, 0, FS / 2000), vmin=low, vmax=high)
    ax.set(xlim=(0, duration), ylim=(0, 4.5), xlabel="Time in query (s)")
    ax.set_yticks([0, 1, 2, 3, 4])
    return im


def peak_selection():
    details = read_json("demo/demo_details.json")
    manifest = read_json("data/manifest.json")
    params = read_json("results/primary/config.json")["selected"]
    track = manifest["music"][details["track_id"]]
    noise = next(n for n in manifest["noise"] if n["noise_id"] == details["noise_id"])
    x, n = (load(ROOT / "data" / m["file"]) for m in (track, noise))
    query, _ = feature(x, {noise["noise_id"]: n}, details["true_offset_s"], 5, 0, noise)
    p = power(query)
    candidates = candidate_peaks(p)
    background = local_background(candidates[0])

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.29), sharex=True, sharey=True,
                             layout="constrained")
    for ax, method, color, label in zip(
        axes, ("M1", "M2"), (BLUE, RUST), ("(a) Fixed gate (M1)", "(b) Local contrast (M2)")
    ):
        show_spectrum(ax, p, p.max(), cmap="Greys")
        selected = pick(candidates, method, params[method]["threshold_db"],
                        background if method == "M2" else None)
        visible = selected[selected[:, 1] * FS / WIN <= 4500]
        ax.scatter((visible[:, 0] * HOP + WIN / 2) / FS, visible[:, 1] * FS / WIN / 1000,
                   s=8.5, facecolor=color, edgecolor="white", linewidth=0.32, alpha=0.95)
        ax.set_title(label, loc="left", fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Frequency (kHz)")
    save(fig, "peak_selection")


def catalog_and_noise():
    report = read_json("results/scale/expanded_catalog_summary.json")
    summary = {row["catalog"]: row for row in report["results"]
               if row["domain"] == "SONYC-UST" and row["snr"] == -10}
    kind = {row["filename"]: row["category"] for row in read_json("data/extension/esc50.json")}
    groups = defaultdict(list)
    for row in read_rows("results/scale/expanded_catalog_predictions.csv"):
        if row["domain"] == "ESC-50" and row["catalog"] == "500" and row["snr"] == "-10":
            groups[kind[row["noise"]]].append(row)
    assert sorted(map(len, groups.values())) == [160, 160, 160]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 2.47), sharey=True, layout="constrained")
    sizes = sorted(summary)
    names = ["engine", "siren", "car_horn"]
    for method, color, marker, displacement in (("M1", BLUE, "s", -.11), ("M2", RUST, "D", .11)):
        ax.plot(sizes, [100 * summary[n]["top1"][method] for n in sizes],
                color=color, marker=marker, lw=1.25, ms=4, label=method)
        pct = [100 * np.mean([row[method] == "1" for row in groups[n]]) for n in names]
        bx.scatter(np.arange(len(names)) + displacement, pct, color=color,
                   marker=marker, s=26, zorder=2)
    ax.set_xscale("log")
    ax.set_xticks(sizes, labels=list(map(str, sizes)))
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set(xlabel="Catalog size (tracks)", ylabel="Top-1 accuracy (%)", ylim=(0, 104))
    ax.set_title("(a) SONYC-UST: added distractors", loc="left", fontsize=9, fontweight="bold")
    bx.set_xticks(range(3), ["Engine", "Siren", "Car horn"])
    bx.set_xlim(-.47, 2.47)
    bx.set_xlabel("ESC-50 noise category")
    bx.set_title("(b) ESC-50: 500-track catalog", loc="left", fontsize=9, fontweight="bold")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    for sub in (ax, bx):
        sub.set_yticks([0, 25, 50, 75, 100])
        sub.grid(axis="y", color="#eeeeee", lw=.5)
        sub.set_axisbelow(True)
    save(fig, "catalog_noise")


def paired_gains():
    primary = defaultdict(dict)
    for row in read_rows("results/primary/predictions.csv"):
        method = row["method"]
        if row["catalog"] == "50" and method in {"M1", "M2"}:
            condition = int(row["duration_s"]), row["snr_db"]
            key = row["track_id"], row["take"], row["noise_id"]
            pair = primary[condition].setdefault(key, {})
            assert method not in pair
            pair[method] = int(row["top1"])

    durations, snrs = (3, 5, 10), ("clean", "10", "0", "-5")
    delta = np.empty((len(durations), len(snrs)))
    for i, seconds in enumerate(durations):
        for j, snr in enumerate(snrs):
            pairs = primary[seconds, snr].values()
            assert len(pairs) == (40 if snr == "clean" else 480)
            delta[i, j] = 100 * np.mean([p["M2"] - p["M1"] for p in pairs])

    clips = defaultdict(lambda: defaultdict(dict))
    for row in read_rows("results/scale/expanded_catalog_predictions.csv"):
        if row["catalog"] == "500" and row["snr"] == "-10":
            cases = clips[row["domain"]][row["noise"]]
            key = row["track"], row["take"], row["start_sample"]
            assert key not in cases
            cases[key] = row["M1"] == "1", row["M2"] == "1"

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained",
                                 gridspec_kw={"width_ratios": (1, 1.24)})
    palette = LinearSegmentedColormap.from_list("gain", ["#f3f4f5", "#427396"])
    ax.imshow(delta, cmap=palette, vmin=0, vmax=10, aspect="auto")
    ax.set_xticks(range(4), ["Clean", "+10", "0", "−5"])
    ax.set_yticks(range(3), [f"{d} s" for d in durations])
    ax.set(xlabel="SNR (dB)", ylabel="Query duration")
    ax.set_title("(a) Primary grid: gain (pp)", loc="left", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(3) + .5, minor=True)
    ax.set_yticks(np.arange(2) + .5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(delta):
        ax.text(j, i, f"{value:+.1f}" if value else "0.0", ha="center", va="center",
                color="white" if value >= 5.5 else INK, fontsize=9)

    bx.axvline(0, color="#444444", linewidth=.8, linestyle="--", zorder=1)
    domains = ("SONYC-UST", "ESC-50")
    expected_cuts = None
    for row, (domain, color, symbol) in enumerate(zip(domains, (BLUE, RUST), ("o", "s"))):
        outcomes = Counter()
        net = []
        assert len(clips[domain]) == 12
        for cases in clips[domain].values():
            assert len(cases) == 40
            if expected_cuts is None:
                expected_cuts = cases.keys()
            assert cases.keys() == expected_cuts
            outcome = Counter(cases.values())
            outcomes.update(outcome)
            net.append(outcome[False, True] - outcome[True, False])
        for count, copies in sorted(Counter(net).items()):
            rows = row + .105 * (np.arange(copies) - (copies - 1) / 2)
            bx.scatter(np.full(copies, 2.5 * count), rows, color=color, marker=symbol,
                       s=26, edgecolor="white", linewidth=.5, zorder=3)
        mean = 2.5 * np.mean(net)
        bx.plot([mean, mean], [row - .34, row + .34], color=color, linewidth=1.5, zorder=2)
        print(f"{domain}: M2 only {outcomes[False, True]}, M1 only {outcomes[True, False]}, "
              f"both correct {outcomes[True, True]}, both wrong {outcomes[False, False]}")
    bx.set(yticks=range(2), yticklabels=domains, ylim=(1.54, -.54), xlim=(-42, 94),
           xlabel="M2 minus M1 top-1 accuracy (pp)")
    bx.set_xticks([-40, -20, 0, 20, 40, 60, 80])
    bx.grid(axis="x", color="#e9e9e9", linewidth=.6, zorder=0)
    bx.set_axisbelow(True)
    bx.set_title("(b) Severe noise: gain by clip", loc="left", fontsize=9, fontweight="bold")
    save(fig, "paired_gains")


def localization_curve():
    rows = [
        row for row in read_rows("results/followup/stress_predictions.csv")
        if row["alignment"] == "off-grid" and row["snr"] == "-10" and row["duration"] == "5"
    ]
    assert len(rows) == 480
    fig, ax = plt.subplots(figsize=(6.1, 1.77), layout="constrained")
    for method, color, style in (("M1", BLUE, "--"), ("M2", RUST, "-")):
        errors = np.sort([abs(float(r[f"{method}_offset_error_ms"])) for r in rows
                          if r[method] == "1"])
        visible = errors[errors <= 80]
        edges = np.unique(np.r_[0, visible, 80])
        rate = 100 * np.searchsorted(errors, edges, side="right") / len(rows)
        ax.step(edges, rate, where="post", color=color, linestyle=style,
                lw=1.35, label=f"{method}: {'fixed' if method == 'M1' else 'adaptive'}")
    ax.axvline(40, color="#636363", linestyle=":", lw=.9)
    ax.text(41, 27, "40 ms criterion", color="#404040", fontsize=7.8)
    ax.set(xlim=(0, 80), ylim=(0, 101), xlabel="Allowed start error (ms)",
           ylabel="Joint success (%)", xticks=range(0, 81, 10), yticks=[0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#eaeaea", lw=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1, .01), ncol=2, frameon=False, fontsize=7.8)
    save(fig, "localization_curve")


def siren_spectrograms():
    demo = read_json("demo/siren_example.json")
    manifest = read_json("data/manifest.json")
    track = next(r for r in manifest["music"] if r["title"] == demo["target"])
    clip = next(r for r in read_json("data/extension/esc50.json")
                if r["filename"] == demo["noise_id"])
    signal = load(ROOT / "data" / track["file"])
    nuisance = load(ROOT / "data/extension" / clip["file"]).copy()
    start = demo["start_sample"]
    music = signal[start:start + len(nuisance)].copy()
    music -= music.mean()
    nuisance -= nuisance.mean()
    q, actual = mix(music, nuisance, -10)
    scale = np.sqrt(np.mean(music**2, dtype="f8") /
                    (np.mean(nuisance**2, dtype="f8") * 0.1))
    component = scale * nuisance
    component *= min(1, 0.99 / np.max(np.abs(music + component)))
    assert abs(actual + 10) < 1e-4
    arrays = [power(component), power(q)]
    absolute = max(p.max() for p in arrays)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.32), sharey=True, layout="constrained")
    for ax, p, title in zip(axes, arrays, ("(a) Scaled siren component", "(b) Siren plus music")):
        show_spectrum(ax, p, absolute)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Frequency (kHz)")
    save(fig, "siren_failure")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    peak_selection()
    catalog_and_noise()
    paired_gains()
    localization_curve()
    siren_spectrograms()
