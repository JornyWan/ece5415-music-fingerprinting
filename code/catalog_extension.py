"""Score the same 5 s crops with more distractors and a second noise set."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
import csv
import ctypes
import hashlib
from itertools import chain
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

import benchmark as b

STATE = None
NATIVE = None
INDEX_INPUTS = None
PREFERRED_SIZES = (50, 100, 250, 500)
METHODS = ("M1", "M2")
SEED = 54151203
SNRS = (0, -5, -10)


def verify_audio(records, folder, expected):
    path_by = [(r, folder / r["file"]) for r in records]

    def one(item):
        r, p = item
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Checksum mismatch: {p}")
        arr = b.load(p)
        if len(arr) != expected * b.FS or np.mean(arr**2) <= 1e-10:
            raise ValueError(f"Bad PCM length or silence: {p}, {len(arr)} samples")
        return arr

    with ThreadPoolExecutor(min(6, max(1, len(path_by)))) as pool:
        return list(pool.map(one, path_by))


def features(track, wave, threshold):
    p = b.power(wave - wave.mean())
    cand = b.candidate_peaks(p)
    bg = b.local_background(cand[0])
    return track, {
        m: b.hashes(b.pick(cand, m, threshold[m], bg if m == "M2" else None)) for m in METHODS
    }


def reference_features(j):
    waves, threshold = INDEX_INPUTS
    return features(j, waves[j], threshold)


def build_indexes(waves, threshold, workers, cached=()):
    global INDEX_INPUTS
    INDEX_INPUTS = (waves, threshold)
    raw = {m: defaultdict(list) for m in METHODS}
    per_track = {m: [] for m in METHODS}
    ctx = (
        ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"))
        if workers > 1
        else nullcontext()
    )
    with ctx as pool:
        js = range(len(waves))
        it = (
            pool.map(reference_features, js, chunksize=8)
            if pool
            else map(reference_features, js)
        )
        for j, feat in chain(it, cached):
            for m, pairs in feat.items():
                per_track[m].append(len(pairs))
                for key, t in pairs:
                    raw[m][key].append((j, t))
            if (j + 1) % 100 == 0:
                print("Indexed", j + 1, "references", flush=True)
    INDEX_INPUTS = None
    return {
        m: {key: np.asarray(v, dtype=np.int32) for key, v in ix.items()}
        for m, ix in raw.items()
    }, per_track


def cached_features(path, extra, thresholds):
    """Read the exact fingerprint occurrences of the added distractors."""
    tables = []
    with np.load(path, allow_pickle=False) as cache:
        for m in METHODS:
            if int(cache[m + "_threshold"].item()) != thresholds[m]:
                raise ValueError(f"Fingerprint cache threshold does not match {m}")
        size = len(extra)
        if list(cache["audio_sha256"][:size]) != [x["sha256"] for x in extra]:
            raise ValueError("Fingerprint cache does not match the distractor manifest")
        for m in METHODS:
            tables.append((cache[m + "_pairs"], cache[m + "_starts"]))

    for i, track in enumerate(extra, start=50):
        assert track["track_id"] == i
        fingerprints = {}
        for m, (pairs, starts) in zip(METHODS, tables):
            local = i - 50
            fingerprints[m] = [
                ((f1, f2, dt), t)
                for f1, f2, dt, t in pairs[starts[local] : starts[local + 1]].tolist()
            ]
        yield i, fingerprints


def votes(keys, index, ntracks, native=True):
    """Exact original offset-bin count, using sparse counts to remove 50-track limit."""
    width, bias = 2048, 512
    stride = ntracks * width
    lists = []
    times = []
    sizes = []
    for key, tq in keys:
        hit = index.get(key)
        if hit is not None:
            lists.append(hit)
            times.append(tq)
            sizes.append(len(hit))
    best = np.zeros(ntracks, dtype=np.int32)
    if not lists:
        return best
    match = np.concatenate(lists, axis=0)
    if NATIVE is not None and native:
        pointer = ctypes.POINTER(ctypes.c_int32)
        s = np.asarray(sizes, dtype=np.int32)
        t = np.asarray(times, dtype=np.int32)
        rc = NATIVE(
            match.ctypes.data_as(pointer),
            s.ctypes.data_as(pointer),
            t.ctypes.data_as(pointer),
            len(lists),
            ntracks,
            best.ctypes.data_as(pointer),
        )
        if rc:
            raise RuntimeError(f"Native offset counting error: {rc}")
        return best
    bins = (match[:, 1] - np.repeat(times, sizes) + 1) // b.OFFSET_WIDTH + bias
    assert bins.min() >= 0 and bins.max() < width
    packed = match[:, 0].astype(np.int64) * width + bins
    qids = np.repeat(np.arange(len(lists), dtype=np.int64), sizes)
    distinct = np.unique(qids * stride + packed) % stride
    cells, cnt = np.unique(distinct, return_counts=True)
    np.maximum.at(best, cells // width, cnt)
    return best


def ordered_scores(scores, truth, sizes, tie):
    if not scores[truth]:
        return {n: 0 for n in sizes}
    better = (scores > scores[truth]) | ((scores == scores[truth]) & (tie < tie[truth]))
    return {n: 1 + int(better[:n].sum()) for n in sizes}


def score(row):
    waves, noises, indexes, threshold, sizes, tie, ntracks = STATE
    domain, track, take, start, level, noise_id = row
    x = waves[track][start : start + 5 * b.FS].copy()
    x -= x.mean()
    if domain != "clean":
        v = noises[domain][noise_id][: len(x)].copy()
        v -= v.mean()
        x, actual = b.mix(x, v, level)
        assert abs(actual - level) < 1e-4
    cand = b.candidate_peaks(b.power(x))
    bg = b.local_background(cand[0])
    out = {n: {} for n in sizes}
    for m in METHODS:
        h = b.hashes(b.pick(cand, m, threshold[m], bg if m == "M2" else None))
        scores = votes(h, indexes[m], ntracks)
        for n, rank in ordered_scores(scores, track, sizes, tie).items():
            out[n][m] = rank
    return [
        dict(
            domain=domain,
            track=track,
            take=take,
            start_sample=start,
            snr=level,
            noise=noise_id,
            catalog=n,
            **out[n],
        )
        for n in sizes
    ]


def interval(sample, key):
    """Two-way paired bootstrap. Keep both cuts within each track/noise cell."""
    tracks = sorted({r["track"] for r in sample})
    noises = sorted({r["noise"] for r in sample})
    assert len(sample) == 2 * len(tracks) * len(noises)
    ti = {x: i for i, x in enumerate(tracks)}
    ni = {x: i for i, x in enumerate(noises)}
    cells = np.zeros((len(tracks), len(noises)))
    for row in sample:
        cells[ti[row["track"]], ni[row["noise"]]] += key(row) / 2
    g = np.random.default_rng(441552)
    rt = g.integers(len(tracks), size=(10000, len(tracks), 1))
    rn = g.integers(len(noises), size=(10000, 1, len(noises)))
    v = cells[rt, rn].mean(axis=(1, 2))
    return [float(x) for x in np.quantile(v, [0.025, 0.975])]


def summarize(rows, sizes, per_track):
    out = {
        "catalog_sizes": sizes,
        "query_seconds": 5,
        "source_track_count": 20,
        "crops_per_track": 2,
        "snrs_db": SNRS,
        "fingerprint_postings": {n: {m: sum(per_track[m][:n]) for m in METHODS} for n in sizes},
        "results": [],
    }
    for domain in sorted({r["domain"] for r in rows}):
        for snr in ("clean", *SNRS):
            domain_snr = [r for r in rows if r["domain"] == domain and r["snr"] == snr]
            if not domain_snr:
                continue
            base = {
                (r["track"], r["take"], r["noise"]): r for r in domain_snr if r["catalog"] == 50
            }
            for n in sizes:
                subset = [r for r in domain_snr if r["catalog"] == n]
                counts = {m: sum(r[m] == 1 for r in subset) for m in METHODS}
                top3 = {m: float(np.mean([0 < r[m] <= 3 for r in subset])) for m in METHODS}

                def change(r, m):
                    prev = base[r["track"], r["take"], r["noise"]]
                    return int(r[m] == 1) - int(prev[m] == 1)

                loss = {m: sum(change(r, m) for r in subset) for m in METHODS}
                assert all(loss[m] <= 0 for m in METHODS)
                delta = lambda row: int(row["M2"] == 1) - int(row["M1"] == 1)
                result = dict(
                    domain=domain,
                    catalog=n,
                    snr=snr,
                    n=len(subset),
                    correct=counts,
                    top1={m: counts[m] / len(subset) for m in METHODS},
                    top3=top3,
                    net_change_from_50=loss,
                )
                if domain != "clean":
                    result["M2_minus_M1_ci95"] = interval(subset, delta)
                    result["change_from_50_ci95"] = {
                        m: interval(subset, lambda r: change(r, m)) for m in METHODS
                    }
                out["results"].append(result)
    return out


def main():
    global STATE, NATIVE
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory with the extra track and noise manifests",
    )
    p.add_argument("--stress", type=Path, required=True, help="Original stress_predictions.csv")
    p.add_argument("--config", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sizes", type=int, nargs="+", default=PREFERRED_SIZES)
    p.add_argument("--skip-external", action="store_true")
    p.add_argument(
        "--native-votes", type=Path, help="Optional compiled offset_count.c for faster counting"
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="Use the packaged fingerprints instead of extra track waveforms",
    )
    opt = p.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)

    if opt.native_votes:
        native_lib = ctypes.CDLL(str(opt.native_votes.resolve()))
        NATIVE = native_lib.count_votes
        pointer = ctypes.POINTER(ctypes.c_int32)
        NATIVE.argtypes = [pointer, pointer, pointer, ctypes.c_int32, ctypes.c_int32, pointer]
        NATIVE.restype = ctypes.c_int
    orig = json.loads((b.ROOT / "data/manifest.json").read_text())
    config = json.loads((opt.config or (b.ROOT / "results/primary/config.json")).read_text())
    threshold = {m: config["selected"][m]["threshold_db"] for m in METHODS}
    n = max(opt.sizes)
    sizes = tuple(sorted(set(opt.sizes)))
    assert sizes[0] == 50
    if n > 50:
        extra = json.loads((opt.data / "fma_extra.json").read_text())[: n - 50]
        assert len(extra) == n - 50
    else:
        extra = []
    assert len({x["fma_track_id"] for x in orig["music"] + extra}) == n
    assert len({x["sha256"] for x in orig["music"] + extra}) == n
    music, noises = b.read_audio(orig)
    cached = ()
    if extra:
        if opt.cache:
            cached = cached_features(opt.cache, extra, threshold)
        else:
            music += verify_audio(extra, opt.data, 30)
    external = [] if opt.skip_external else json.loads((opt.data / "esc50.json").read_text())
    outside = dict(zip((x["filename"] for x in external), verify_audio(external, opt.data, 5)))
    noise_sets = {"SONYC-UST": noises, "ESC-50": outside}
    # Insert distractors into the tie order without reordering the original 50.
    u = np.random.default_rng(SEED).random(n)
    u[b.TIE_ORDER] = np.sort(u[:50])
    tie = u.argsort().argsort()
    orig_rows = list(csv.DictReader(opt.stress.open()))
    original = {
        (int(x["track"]), int(x["take"]), x["noise"], x["snr"]): x
        for x in orig_rows
        if x["alignment"] == "off-grid"
    }
    tasks = []
    for (j, take, v, d), x in original.items():
        start = int(x["start_sample"])
        if d == "clean":
            tasks.append(("clean", j, take, start, "clean", ""))
            tasks.extend(("ESC-50", j, take, start, l, k) for k in outside for l in SNRS)
        else:
            tasks.append(("SONYC-UST", j, take, start, int(d), v))
    print("Reference count:", n, "queries:", len(tasks), "thresholds:", threshold, flush=True)
    tic = monotonic()
    indexes, per_track = build_indexes(music, threshold, opt.workers, cached)
    print("Indexes built in", round(monotonic() - tic, 1), "s", flush=True)
    # Compare both vote counters on the original 50 before scoring all queries.
    for j in [0, 7, 19]:
        query = music[j][317 : 317 + 5 * b.FS]
        cand = b.candidate_peaks(b.power(query - query.mean()))
        for m, idx in indexes.items():
            h = b.hashes(
                b.pick(
                    cand, m, threshold[m], b.local_background(cand[0]) if m == "M2" else None
                )
            )
            small = {}
            for k, _ in h:
                if k in idx:
                    hit = idx[k]
                    small[k] = hit[hit[:, 0] < 50]
            expected, _, _ = b.votes(h, small)
            got = votes(h, idx, n)
            np.testing.assert_array_equal(got[:50], expected)
            if NATIVE is not None:
                np.testing.assert_array_equal(got, votes(h, idx, n, native=False))
    STATE = (music, noise_sets, indexes, threshold, sizes, tie, n)
    ctx = (
        ProcessPoolExecutor(max_workers=opt.workers, mp_context=mp.get_context("fork"))
        if opt.workers > 1
        else nullcontext()
    )
    rows = []
    matched = 0
    with ctx as pool:
        it = pool.map(score, tasks, chunksize=12) if pool else map(score, tasks)
        for i, batch in enumerate(it, 1):
            o = batch[0]
            if o["domain"] != "ESC-50":
                expected = original[o["track"], o["take"], o["noise"], str(o["snr"])]
                assert all(o[m] == int(expected[m]) for m in METHODS), (o, expected)
                matched += 1
            rows.extend(batch)
            if i % 500 == 0:
                print(i, "queries scored", flush=True)
    assert matched == len(original)
    with (opt.out / "expanded_catalog_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = summarize(rows, sizes, per_track)
    result["verified_original_50_matches"] = matched
    result["threshold_db"] = threshold
    result["test_noise_ids"] = {
        "SONYC-UST": sorted({x[2] for x in original if x[2]}),
        "ESC-50": list(outside),
    }
    (opt.out / "expanded_catalog_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Exact original parity:",
        matched,
        "queries; wrote",
        len(rows),
        "query-catalog rows.",
        flush=True,
    )


if __name__ == "__main__":
    main()
