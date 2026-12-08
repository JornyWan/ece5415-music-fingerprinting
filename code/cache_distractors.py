"""Extract the index input for the 450 distractors; never reads query results."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

import benchmark as fp


def extract(row, data, thresholds):
    path = data / row["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Wrong source audio: {path}")
    waveform = fp.load(path)
    if len(waveform) != 30 * fp.FS:
        raise ValueError(f"Expected a 30-second excerpt: {path}")
    candidates = fp.candidate_peaks(fp.power(waveform - waveform.mean()))
    background = fp.local_background(candidates[0])
    pairs = {}
    for method, threshold in thresholds.items():
        peaks = fp.pick(candidates, method, threshold, background if method == "M2" else None)
        pairs[method] = np.asarray(
            [(*key, anchor) for key, anchor in fp.hashes(peaks)], dtype=np.int16
        ).reshape(-1, 4)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tracks = json.loads((args.data / "fma_extra.json").read_text())
    config = json.loads(args.config.read_text())
    thresholds = {m: config["selected"][m]["threshold_db"] for m in ("M1", "M2")}
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda row: extract(row, args.data, thresholds), tracks))

    cache = {"audio_sha256": [row["sha256"] for row in tracks]}
    for method, threshold in thresholds.items():
        entries = [result[method] for result in results]
        cache[method + "_pairs"] = np.concatenate(entries)
        cache[method + "_starts"] = np.cumsum([0] + [len(a) for a in entries])
        cache[method + "_threshold"] = threshold
    np.savez_compressed(args.out, **cache)


if __name__ == "__main__":
    main()
