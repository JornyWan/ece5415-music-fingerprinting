"""Reproduce the selected ESC-50 failure shown in the presentation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import benchmark as fp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = fp.ROOT / "data"
    tracks = json.loads((data / "manifest.json").read_text())["music"]
    extension = data / "extension"
    noise_manifest = json.loads((extension / "esc50.json").read_text())
    noise_id = "2-70052-A-42.wav"
    noise_entry = next(row for row in noise_manifest if row["filename"] == noise_id)
    noise_file = extension / noise_entry["file"]
    if sha256(noise_file.read_bytes()).hexdigest() != noise_entry["sha256"]:
        raise ValueError(f"Unexpected audio for {noise_id}")

    # This example was selected after evaluation.
    truth_id, start_sample = 2, 62111
    noise = fp.load(noise_file).copy()
    noise -= noise.mean()
    waveforms = [fp.load(data / row["file"]) for row in tracks]
    crop = waveforms[truth_id][start_sample : start_sample + len(noise)].copy()
    crop -= crop.mean()
    query, actual_snr = fp.mix(crop, noise, -10)
    refs = [fp.power(x - x.mean()) for x in waveforms]
    candidates = fp.candidate_peaks(fp.power(query))
    result = {
        "target": tracks[truth_id]["title"],
        "start_sample": start_sample,
        "noise_id": noise_id,
        "snr_db": round(actual_snr, 4),
        "methods": {},
    }
    for method, threshold in (("M1", 40), ("M2", 10)):
        index, _, _ = fp.build_index(refs, method, threshold)
        bg = fp.local_background(candidates[0]) if method == "M2" else None
        pairs = fp.hashes(fp.pick(candidates, method, threshold, bg))
        scores, _, _ = fp.votes(pairs, index)
        order = fp.ranking(scores, len(tracks), positive=True)
        result["methods"][method] = {
            "top_title": tracks[order[0]]["title"],
            "correct_track_rank": order.index(truth_id) + 1,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
