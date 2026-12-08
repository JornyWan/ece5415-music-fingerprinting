"""Run the main recording retrieval benchmark."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import subprocess
from time import thread_time

import numpy as np
import scipy
from scipy.fft import rfft
from scipy.ndimage import maximum_filter, median_filter

ROOT = Path(__file__).resolve().parents[1]
FS, WIN, HOP = 16000, 512, 160
WINDOW = np.hanning(WIN).astype(np.float32)
LENGTHS, SNRS, CATALOGS = (3, 5, 10), (10, 0, -5), (20, 30, 50)
METHODS = ("M0", "M1", "M2")
CAP, TILE, FANOUT, OFFSET_WIDTH = 8, 20, 5, 2
THRESHOLDS = {"M1": (25, 40, 55), "M2": (6, 10, 14)}
TIE_ORDER = np.random.default_rng(991).permutation(50)
TIE_RANK = np.argsort(TIE_ORDER)


def load(path):
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(FS),
            "-",
        ]
    )
    return np.frombuffer(pcm, dtype="<f4")


def power(x):
    # Use complete windows only; no center padding.
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP]
    return np.abs(rfft(frames * WINDOW, axis=1)) ** 2


def mix(x, noise, snr):
    px, pv = np.mean(x * x, dtype=np.float64), np.mean(noise * noise, dtype=np.float64)
    if px <= 0 or pv <= 0:
        raise ValueError("Cannot mix a silent input")
    a = np.sqrt(px / (pv * 10.0 ** (snr / 10.0)))
    n = (a * noise).astype(np.float32)
    y = x + n
    g = min(1.0, 0.99 / np.max(np.abs(y)))
    return (g * y).astype(np.float32), float(
        10 * np.log10(px / np.mean(n * n, dtype=np.float64))
    )


def normalized(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def spectral_index(refs):
    out = {}
    for duration in LENGTHS:
        t = (duration * FS - WIN) // HOP + 1
        windows = []
        for p in refs:
            run = np.concatenate(
                (np.zeros((1, p.shape[1])), np.cumsum(p, axis=0, dtype=np.float64))
            )
            # Slide a query-length window in steps of five hops (50 ms).
            starts = np.arange(0, len(p) - t + 1, 5)
            windows.append(normalized((run[starts + t] - run[starts]) / t).astype(np.float32))
        out[duration] = np.stack(windows)
    return out


def candidate_peaks(p):
    a = 10 * np.log10(p + 1e-10)
    k_first, k_end = 4, 193  # 125–6000 Hz
    b = a[:, k_first:k_end].copy()
    local = b == maximum_filter(b, size=(7, 9), mode="nearest")
    m, k = np.where(local & (b > b.max() - 70))
    vals = b[m, k]
    return b, m, k, vals, k_first


def local_background(a):
    # Estimate the floor per bin over 500 ms, then smooth across frequency.
    return np.stack(
        [
            median_filter(np.median(a[i : i + 50], axis=0), size=5, mode="nearest")
            for i in range(0, len(a), 50)
        ]
    )


def pick(cand, mode, threshold, background=None):
    a, m, k, v, k_first = cand
    if mode == "M1":
        quality = v - a.max()
        mask = quality >= -threshold
    else:
        quality = v - background[m // 50, k]
        mask = quality >= threshold
    loc = np.flatnonzero(mask)
    if not len(loc):
        return np.empty((0, 2), dtype=np.int32)
    # Cap each 200 ms block; M1 ranks by level and M2 by contrast.
    best = np.lexsort((k[loc], m[loc], -quality[loc], m[loc] // TILE))
    loc = loc[best]
    bounds = np.r_[0, np.flatnonzero(np.diff(m[loc] // TILE)) + 1, len(loc)]
    take = np.concatenate([loc[a : min(b, a + CAP)] for a, b in zip(bounds[:-1], bounds[1:])])
    take = take[np.lexsort((k[take], m[take]))]
    return np.column_stack((m[take], k[take] + k_first))


def hashes(peaks):
    result = []
    if not len(peaks):
        return result
    times = peaks[:, 0]
    # Pair with up to five peaks in [50, 500) ms; deduplicate keys per anchor.
    for t, k in peaks.tolist():
        a, b = np.searchsorted(times, (t + 5, t + 50), side="left")
        keys = dict.fromkeys(
            (k // 2, k2 // 2, (t2 - t + 1) // 2)
            for t2, k2 in peaks[a : min(a + FANOUT, b)].tolist()
        )
        result.extend((key, t) for key in keys)
    return result


def build_index(refs, mode, threshold):
    index = defaultdict(list)
    density = []
    for track, p in enumerate(refs):
        c = candidate_peaks(p)
        peaks = pick(c, mode, threshold, local_background(c[0]) if mode == "M2" else None)
        density.append(len(peaks) / 30)
        for key, t in hashes(peaks):
            index[key].append((track, t))
    return (
        {k: np.asarray(v, dtype=np.int32) for k, v in index.items()},
        float(np.mean(density)),
        sum(map(len, index.values())),
    )


def votes(keys, index, keep_hist=False):
    # Pack query, track and offset so repeated hits cannot vote twice.
    width, bias = 2048, 512  # offsets in 20 ms bins, valid for <=30 s refs
    stride = 50 * width
    lists = []
    times = []
    sizes = []
    for key, tq in keys:
        hit = index.get(key)
        if hit is not None and len(hit):
            lists.append(hit)
            times.append(tq)
            sizes.append(len(hit))
    if not lists:
        return (
            np.zeros(50, dtype=np.int32),
            np.full(50, np.nan),
            Counter() if keep_hist else None,
        )
    match = np.concatenate(lists, axis=0)
    bins = (match[:, 1] - np.repeat(times, sizes) + 1) // OFFSET_WIDTH + bias
    packed = match[:, 0].astype(np.int64) * width + bins
    query_index = np.repeat(np.arange(len(lists), dtype=np.int64), sizes)
    distinct = np.unique(query_index * stride + packed) % stride
    hist = np.bincount(distinct, minlength=stride).reshape(50, width)
    arg = hist.argmax(axis=1)
    best = hist[np.arange(50), arg].astype(np.int32)
    offsets = (arg - bias) * OFFSET_WIDTH * HOP / FS
    offsets[best == 0] = np.nan
    lookup = None
    if keep_hist:
        lookup = Counter(
            {(int(j), int(off - bias)): int(hist[j, off]) for j, off in zip(*np.nonzero(hist))}
        )
    return best, offsets, lookup


def ranking(scores, size, positive=False):
    ids = np.arange(size)
    if positive:
        ids = ids[scores[:size] > 0]
    return ids[np.lexsort((TIE_RANK[ids], -scores[ids]))].tolist()


def design(manifest):
    rng = np.random.default_rng(54152026)
    take_order = [rng.permutation(3).tolist() for _ in range(20)]
    ndev = [d for d in manifest["noise"] if d["split"] == "dev"]
    ntest = [d for d in manifest["noise"] if d["split"] == "test"]
    for split, nset in [("dev", ndev), ("test", ntest)]:
        # One disjoint 10 s base crop tunes and two test, per query track.
        idxs = [0] if split == "dev" else [1, 2]
        for track in range(20):
            for take in idxs:
                start = 10 * take_order[track][take]
                for duration in ((10,) if split == "dev" else LENGTHS):
                    yield split, track, take, start, duration, "clean", None
                    for d in nset:
                        for snr in ((0,) if split == "dev" else SNRS):
                            yield split, track, take, start, duration, snr, d


def feature(x, noise, start, duration, snr, nrow):
    x = x[start * FS : (start + duration) * FS].copy()
    x -= np.mean(x)
    if nrow:
        v = noise[nrow["noise_id"]][: duration * FS].copy()
        v -= np.mean(v)
        x, actual = mix(x, v, snr)
        if abs(actual - snr) > 1e-4:
            raise RuntimeError(f"SNR mismatch {actual} != {snr}")
    else:
        actual = None
    return x, actual


def read_audio(manifest, check=True):
    def get(d, n):
        pp = ROOT / "data" / d["file"]
        if check and hashlib.sha256(pp.read_bytes()).hexdigest() != d["sha256"]:
            raise RuntimeError(f"Checksum mismatch: {pp}")
        x = load(pp)
        if len(x) != n * FS or np.mean(x * x) <= 1e-10:
            raise ValueError(f"Bad PCM length or silence: {pp} ({len(x)})")
        return x

    return [get(d, 30) for d in manifest["music"]], {
        d["noise_id"]: get(d, 10) for d in manifest["noise"]
    }


_TEST_STATE = None


def score_case(case):
    # Time the scoring thread so worker scheduling does not inflate latency.
    music, noise, spectra, indexes, selected = _TEST_STATE
    _, j, take, start, duration, snr, nrow = case
    x, actual = feature(music[j], noise, start, duration, snr, nrow)
    tic = thread_time()
    p = power(x)
    tp = thread_time() - tic
    tic = thread_time()
    m0 = np.max(spectra[duration] @ normalized(p.mean(axis=0)), axis=1)
    models = {"M0": (m0, np.full(50, np.nan), 0, 0, (tp + thread_time() - tic) * 1000)}
    tic = thread_time()
    c = candidate_peaks(p)
    tc = thread_time() - tic
    for method in ("M1", "M2"):
        tic = thread_time()
        pk = pick(
            c,
            method,
            selected[method]["threshold_db"],
            local_background(c[0]) if method == "M2" else None,
        )
        h = hashes(pk)
        scores, offsets, _ = votes(h, indexes[method])
        models[method] = (
            scores,
            offsets,
            len(h),
            len(pk),
            (tp + tc + thread_time() - tic) * 1000,
        )
    rows = []
    for method, (scores, offsets, npairs, npeaks, ms) in models.items():
        for size in CATALOGS:
            tic = thread_time()
            order = ranking(scores, size, positive=(method != "M0"))
            t_rank = thread_time() - tic
            guess = order[0] if order else None
            rank = order.index(j) + 1 if j in order else 0
            rows.append(
                dict(
                    track_id=j,
                    take=take,
                    start_s=start,
                    duration_s=duration,
                    snr_db=snr,
                    actual_snr_db=actual,
                    noise_id=nrow["noise_id"] if nrow else "",
                    noise_group=nrow["group"] if nrow else "clean",
                    catalog=size,
                    method=method,
                    rank=rank,
                    top1=int(rank == 1),
                    top3=int(0 < rank <= 3),
                    predicted_id=guess,
                    predicted_score=round(float(scores[guess]), 6) if guess is not None else 0,
                    truth_score=round(float(scores[j]), 6),
                    truth_offset_s=(
                        round(float(offsets[j]), 3) if np.isfinite(offsets[j]) else ""
                    ),
                    fingerprints=npairs,
                    peaks=npeaks,
                    query_ms=round(ms + t_rank * 1000, 5),
                )
            )
    return rows


def main():
    global _TEST_STATE
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--workers", type=int, default=1, help="Use fork workers on Linux/macOS; 1 is portable."
    )
    ap.add_argument("--out", type=Path, default=ROOT / "reproduced" / "primary")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    music, noise = read_audio(manifest)
    assert len(music) == 50 and len(noise) == 18
    assert not {d["sensor_id"] for d in manifest["noise"] if d["split"] == "dev"} & {
        d["sensor_id"] for d in manifest["noise"] if d["split"] == "test"
    }
    pre = [power(x - x.mean()) for x in music]
    spectra = spectral_index(pre)
    plan = list(design(manifest))
    print("Query conditions:", dict(Counter(x[0] for x in plan)), flush=True)

    # Tune on noisy development crops only. Break ties by MRR, then by grid midpoint.
    dev = []
    grid = []
    for split, j, i, start, duration, snr, nrow in plan:
        if split != "dev" or not nrow:
            continue
        x, _ = feature(music[j], noise, start, duration, snr, nrow)
        c = candidate_peaks(power(x))
        dev.append((j, c, local_background(c[0])))
    indexes = {}
    selected = {}
    for method, thresholds in THRESHOLDS.items():
        choices = []
        for t in thresholds:
            ind, density, pairs = build_index(pre, method, t)
            rr = []
            for j, c, bkg in dev:
                scr, _, _ = votes(hashes(pick(c, method, t, bkg)), ind)
                order = ranking(scr, 50, positive=True)
                rr.append(1 / (1 + order.index(j)) if j in order else 0)
            top = float(np.mean(np.asarray(rr) == 1))
            mrr = float(np.mean(rr))
            row = {
                "method": method,
                "threshold_db": t,
                "dev_n": len(rr),
                "top1": top,
                "mrr": mrr,
                "reference_peaks_per_s": density,
                "index_pairs": pairs,
            }
            grid.append(row)
            choices.append(((top, mrr, -abs(t - thresholds[1])), t, ind, row))
        _, t, ind, row = max(choices, key=lambda x: x[0])
        indexes[method] = ind
        selected[method] = row
        print("Frozen:", row, flush=True)
    (out / "config.json").write_text(
        json.dumps(
            {
                "sample_rate": FS,
                "window": WIN,
                "hop": HOP,
                "dev_grid": grid,
                "selected": selected,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "platform": platform.platform(),
                "timing": "thread CPU milliseconds",
                "workers": args.workers,
            },
            indent=2,
        )
        + "\n"
    )

    cols = [
        "track_id",
        "take",
        "start_s",
        "duration_s",
        "snr_db",
        "actual_snr_db",
        "noise_id",
        "noise_group",
        "catalog",
        "method",
        "rank",
        "top1",
        "top3",
        "predicted_id",
        "predicted_score",
        "truth_score",
        "truth_offset_s",
        "fingerprints",
        "peaks",
        "query_ms",
    ]
    tests = [o for o in plan if o[0] == "test"]
    _TEST_STATE = (music, noise, spectra, indexes, selected)
    ctx = (
        ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork"))
        if args.workers > 1
        else nullcontext()
    )
    with ctx as pool, (out / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        batches = pool.map(score_case, tests, chunksize=8) if pool else map(score_case, tests)
        for ni, batch in enumerate(batches, 1):
            w.writerows(batch)
            if ni % 600 == 0:
                f.flush()
                print(f"Test mixtures processed: {ni}", flush=True)
    print("Wrote test predictions:", ni * len(METHODS) * len(CATALOGS), flush=True)


if __name__ == "__main__":
    main()
