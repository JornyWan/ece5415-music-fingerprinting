"""Draw the paper exhibits from the packaged experiment inputs and outputs."""

from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from benchmark import FS, HOP, WIN, candidate_peaks, feature, hashes, load, local_background, pick, power
from extra_figures import read_rows
from make_figures import INK, ROOT, read_json

BLUE, RUST, GRAY = "#244f72", "#a54632", "#606a72"
GRID = "#e7ebed"
SPECTRUM = LinearSegmentedColormap.from_list(
    "spectrum", ["#f7f7f5", "#d9e4e9", "#849eaf", "#355369", "#182433"]
)


def small_title(ax, label):
    ax.set_title(label, loc="left", fontsize=9, fontweight="bold", pad=8)


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.svg", dpi=165)
    plt.close(fig)


def demo():
    details = read_json("demo/demo_details.json")
    manifest = read_json("data/manifest.json")
    music = load(ROOT / "data" / manifest["music"][details["track_id"]]["file"])
    noise = next(x for x in manifest["noise"] if x["noise_id"] == details["noise_id"])
    raw_noise = load(ROOT / "data" / noise["file"])
    start = details["true_offset_s"]
    clean, _ = feature(music, {}, start, 5, "clean", None)
    query, _ = feature(music, {noise["noise_id"]: raw_noise}, start, 5, 0, noise)
    n = raw_noise[:len(clean)].copy()
    n -= n.mean()
    n *= np.sqrt(np.mean(clean ** 2, dtype="f8") / np.mean(n ** 2, dtype="f8"))
    mixed = clean + n
    gain = min(1.0, .99 / np.max(np.abs(mixed)))
    assert np.allclose(query, mixed * gain, atol=1e-6)
    return music, clean * gain, n * gain, query, details


def spec(ax, p, top, bounds):
    db = 10 * np.log10(np.maximum(p.T / top, 1e-10))
    a, b = bounds
    return ax.imshow(
        db, origin="lower", aspect="auto", interpolation="nearest",
        extent=(a - .005, b - .005, -.5 * FS / WIN / 1000, (len(db) - .5) * FS / WIN / 1000),
        vmin=-52, vmax=0, cmap=SPECTRUM,
    )


def components(example, out):
    _, clean, noise, query, _ = example
    pieces = [power(x) for x in (clean, noise, query)]
    top = max(p.max() for p in pieces)
    f, axs = plt.subplots(1, 3, figsize=(7.05, 2.22), sharey=True, layout="constrained")
    labels = ("(a) Catalog excerpt", "(b) Scaled street noise", "(c) Query at 0 dB")
    for ax, p, label in zip(axs, pieces, labels, strict=True):
        im = spec(ax, p, top, (0, len(p) * HOP / FS))
        ax.set(xlim=(0, 5), ylim=(0, 4.0), xticks=[0, 2, 4], xlabel="Time (s)")
        small_title(ax, label)
    axs[0].set_ylabel("Frequency (kHz)")
    cb = f.colorbar(im, ax=axs, aspect=14, shrink=.82, pad=.035, ticks=[-52, -26, 0])
    cb.set_label("Power (dB)")
    save(f, out, "components")


def thresholds(query, out):
    A, m, k, v, first = candidate_peaks(power(query))
    background = local_background(A)
    configs = read_json("results/primary/config.json")["selected"]
    cutoff = A.max() - configs["M1"]["threshold_db"]
    local = background + configs["M2"]["threshold_db"]
    fixed = v >= cutoff
    adapt = v >= local[m // 50, k]
    block = max(
        range(len(local)),
        key=lambda i: min(np.sum((m // 50 == i) & fixed & ~adapt),
                          np.sum((m // 50 == i) & adapt & ~fixed)),
    )
    freq = (np.arange(A.shape[1]) + first) * FS / WIN / 1000
    shift = float(A.max())
    fig, ax = plt.subplots(figsize=(7.05, 2.7), layout="constrained")
    ax.plot(freq, local[block] - shift, lw=1.3, color=RUST, label="M2 cutoff: local background + 10 dB")
    ax.axhline(cutoff - shift, color=BLUE, lw=1.15, linestyle="--", label="M1 cutoff: clip maximum − 40 dB")
    for mask, marker, color, alpha, text in [
        (~fixed & ~adapt, ".", "#aeb6bb", .75, "Neither"),
        (fixed & adapt, "o", INK, .52, "Both"),
        (fixed & ~adapt, "s", BLUE, .95, "M1 only"),
        (~fixed & adapt, "^", RUST, .95, "M2 only"),
    ]:
        use = mask & (m // 50 == block)
        ax.scatter(freq[k[use]], v[use] - shift, color=color, marker=marker,
                   s=17 if marker != "." else 10, label=text, alpha=alpha, zorder=3)
    ax.set(xlim=(.1, 6.02), ylim=(-72, 3), xlabel="Frequency (kHz)",
           ylabel="Candidate level (dB)\nrelative to clip maximum")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.legend(ncols=3, loc="lower left", frameon=True, facecolor="white",
              edgecolor="#e2e5e7", framealpha=1, fontsize=7.4, columnspacing=1.0)
    small_title(ax, f"Observed candidates in one query block, {block/2:.1f}–{(block+1)/2:.1f} s")
    save(fig, out, "thresholds")
    print("Threshold illustration block (s)", block / 2)


def pairs_at(peaks, anchor):
    frames = peaks[:, 0]
    lo, hi = np.searchsorted(frames, [anchor + 5, anchor + 50], side="left")
    seen = {}
    for m, k in peaks[frames == anchor]:
        for n, j in peaks[lo:min(hi, lo + 5)]:
            key = (k // 2, j // 2, (n - m + 1) // 2)
            seen.setdefault(key, ((m, k), (n, j)))
    return seen


def matching_clocks(example, out):
    music, _, _, query, details = example
    r = power(music - music.mean())
    p = power(query)
    threshold = read_json("results/primary/config.json")["selected"]["M2"]["threshold_db"]
    ps = []
    for array in (p, r):
        c = candidate_peaks(array)
        ps.append(pick(c, "M2", threshold, local_background(c[0])))
    qp, rp = ps
    offset = details["true_offset_s"] * FS // HOP
    matched = []
    for anchor, sep in [(135, 12), (248, None)]:
        qv, rv = pairs_at(qp, anchor), pairs_at(rp, anchor + offset)
        key = next(
            h for h in qv if h in rv and
            (sep is None or (qv[h][1][0] - anchor == sep and rv[h][1][0] - anchor - offset == sep))
        )
        assert (key, anchor) in hashes(qp) and (key, anchor + offset) in hashes(rp)
        matched.append((qv[key], rv[key]))
    rows = read_rows("demo/offset_votes.csv")
    ids = sorted({int(row["track_id"]) for row in rows})
    actual = details["track_id"]
    den = next(i for i in ids if i != actual)
    fig = plt.figure(figsize=(7.05, 3.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.2, 1))
    ax1, ax2, ax3 = [fig.add_subplot(s) for s in (grid[0,0], grid[1,0], grid[:,1])]
    ref = r[offset:offset + len(p)]
    peak = max(p.max(), ref.max())
    for ix, (ax, mat, start) in enumerate(((ax1, p, 0), (ax2, ref, offset*HOP/FS))):
        spec(ax, mat, peak, (start, start + len(mat)*HOP/FS))
        for pair, label, color in zip(matched, "AB", (BLUE, RUST), strict=True):
            m, k = np.array(pair[ix]).T
            x, y = m*HOP/FS, k*FS/WIN/1000
            ax.plot(x, y, color=color, linewidth=1.5, marker="o", markersize=4,
                    markeredgecolor="white", markeredgewidth=.65, zorder=4)
            ax.annotate(label, (x[0], y[0]), xytext=(-7, 7), textcoords="offset points",
                        color=color, weight="bold", bbox=dict(fc="white", ec="none", pad=.8))
        ax.set(xlim=(start+.95, start+3.1), ylim=(0, 3.4), yticks=[0, 1.5, 3],
               xticks=np.arange(start+1, start+3.1, .5))
        ax.set_ylabel("kHz")
        ax.set_xlabel("Query time (s)" if ix == 0 else "Reference time (s)")
        small_title(ax, "(a) Two matches in the mixture" if ix == 0 else "(b) Same keys, shifted by 10 s")
    for j, color, label in ((den, GRAY, "Best incorrect"), (actual, BLUE, "Correct track")):
        xy = [(float(rr["offset_seconds"]), int(rr["votes"])) for rr in rows if int(rr["track_id"]) == j]
        xs, ys = np.array(xy).T
        assert max(ys) == (111 if j == actual else 3)
        ax3.vlines(xs, 0, ys, color=color, linewidth=.9, alpha=.9, label=label)
    ax3.set(xlim=(-2, 27), ylim=(0, 125), xlabel="Proposed start (s)", ylabel="Votes")
    ax3.legend(loc="upper right", frameon=False, fontsize=8)
    ax3.annotate("111 at 10.00 s", (10, 111), xytext=(1.2, 91), color=BLUE,
                 arrowprops=dict(arrowstyle="-", color=BLUE, linewidth=.65), fontsize=8)
    ax3.grid(axis="y", color=GRID, lw=.55)
    ax3.set_axisbelow(True)
    small_title(ax3, "(c) Votes from all matching keys")
    save(fig, out, "matching_clocks")


def effects(out):
    review = read_json("results/followup/review_summary.json")
    subset = [i for i in read_json("results/scale/expanded_catalog_summary.json")["results"]
              if i["snr"] == -10 and i["catalog"] == 500]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.05, 2.68), layout="constrained")
    levels = ("0", "-5", "-10")
    for y, tag in enumerate(levels):
        before = 100 * review["offset_ablation_5sec_off_grid"][tag]["top1_without_offset"]
        after = 100 * review["offset_ablation_5sec_off_grid"][tag]["top1_with_offset"]
        ax.hlines(y, before, after, color="#96a6b3", lw=1.8)
        ax.plot(before, y, marker="o", markersize=5.3, markerfacecolor="white", markeredgecolor=BLUE,
                label="Any offset" if y == 0 else None)
        ax.plot(after, y, marker="s", markersize=4.6, color=BLUE,
                label="Coherent offset" if y == 0 else None)
    ax.set(xlim=(0, 101), ylim=(2.7, -.55), xlabel="Top-1 accuracy (%)",
           yticks=range(3), yticklabels=["0 dB", "−5 dB", "−10 dB"])
    ax.legend(loc="lower left", frameon=False, fontsize=7.6, ncols=2, columnspacing=.8, handletextpad=.25)
    small_title(ax, "(a) Alter the vote rule; keep M1 peaks")
    check = review["paired_track_and_noise_bootstrap"]["-10"]
    estim = [(100 * check["delta"], 100 * check["lo95"], 100 * check["hi95"])]
    for domain in ("SONYC-UST", "ESC-50"):
        item = next(r for r in subset if r["domain"] == domain)
        lo, hi = item["M2_minus_M1_ci95"]
        estim.append((100*(item["top1"]["M2"]-item["top1"]["M1"]), 100*lo, 100*hi))
    bx.axvline(0, lw=.8, ls="--", color=GRAY)
    for y, (v, lo, hi) in enumerate(estim):
        bx.errorbar(v, y, xerr=[[v-lo], [hi-v]], marker="D", markerfacecolor=RUST, markeredgecolor=RUST,
                    color=RUST, lw=1.25, capsize=3, markersize=4.3)
    bx.set(xlim=(-10,60), ylim=(2.7,-.55), xlabel="M2 minus M1 at −10 dB (percentage points)",
           yticks=range(3), yticklabels=["SONYC, 50 tracks", "SONYC, 500", "ESC-50, 500"])
    small_title(bx, "(b) Alter the peak rule; keep offset voting")
    for axis in (ax, bx):
        axis.grid(axis="x", color=GRID, linewidth=.55)
        axis.set_axisbelow(True)
    save(fig, out, "effects")


def per_clip(out):
    domains = ("SONYC-UST", "ESC-50")
    data = {d:defaultdict(list) for d in domains}
    for r in read_rows("results/scale/expanded_catalog_predictions.csv"):
        if r["catalog"] == "500" and r["snr"] == "-10":
            data[r["domain"]][r["noise"]].append(r)
    source = (
        {x["noise_id"]: x["group"] for x in read_json("data/manifest.json")["noise"]},
        {x["filename"]: x["category"] for x in read_json("data/extension/esc50.json")},
    )
    fig, axs = plt.subplots(1, 2, figsize=(7.05, 3.36), sharex=True, layout="constrained")
    for ix, (ax, domain) in enumerate(zip(axs, domains, strict=True)):
        stats = []
        for clip, rows in data[domain].items():
            assert len(rows)==40
            a, b = [100*np.mean([int(r[m])==1 for r in rows]) for m in ("M1", "M2")]
            stats.append((source[ix][clip].replace("_"," "), a, b, clip))
        assert len(stats)==12
        stats.sort(key=lambda x: (x[2]-x[1],x[3]),reverse=True)
        y = np.arange(12)
        labels, fixed, adaptive, _ = zip(*stats, strict=True)
        for i, a, b in zip(y, fixed, adaptive, strict=True):
            ax.hlines(i, a, b, color="#9faab2" if b>=a else "#c47767", linewidth=1.25)
        ax.scatter(fixed, y, label="M1: fixed", marker="s", facecolors="white", edgecolors=BLUE, s=18, zorder=3)
        ax.scatter(adaptive, y, label="M2: adaptive", marker="D", color=RUST, s=15, zorder=4)
        ax.set(yticks=y, yticklabels=[f"{i+1:02d}  {lab}" for i,lab in enumerate(labels)],
               ylim=(11.7,-.6), xlim=(-3,103), xticks=[0,25,50,75,100], xlabel="Top-1 accuracy (%)")
        ax.tick_params(axis="y", length=0, pad=4, labelsize=7.1)
        small_title(ax, f"({chr(97+ix)}) {domain} · 12 clips")
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.set_axisbelow(True)
    handles, labels = axs[0].get_legend_handles_labels()
    axs[0].legend(handles, labels, loc="upper center", bbox_to_anchor=(.51,-.16), ncols=2,
                  frameon=False, fontsize=7.7)
    save(fig, out, "per_clip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced" / "report_figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ex = demo()
    components(ex, args.out)
    thresholds(ex[3], args.out)
    matching_clocks(ex, args.out)
    effects(args.out)
    per_clip(args.out)


if __name__ == "__main__":
    main()
