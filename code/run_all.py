"""Rerun the three experiment groups and compare them with the submitted results."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent


def run(script, *args):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, str(CODE / script), *map(str, args)]
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument(
        "--native-votes", type=Path, help="Optional offset_count shared library"
    )
    parser.add_argument(
        "--rebuild-distractors",
        action="store_true",
        help="Read restored FMA audio rather than the bundled fingerprints",
    )
    args = parser.parse_args()
    dest = args.out.resolve()
    expected = ROOT / "results"
    if dest == ROOT or dest == expected or expected in dest.parents:
        parser.error("choose a separate output directory, such as reproduced/")
    if args.workers > 1 and os.name == "nt":
        parser.error("use --workers 1 on Windows")

    primary, followup, scale = (dest / name for name in ("primary", "followup", "scale"))
    demo = dest / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    config = primary / "config.json"
    workers = ("--workers", args.workers)

    run("benchmark.py", "--out", primary, *workers)
    run("analyze.py", "--results", primary)
    run("stress_check.py", "--config", config, "--out", followup, *workers)
    run("offset_ablation.py", followup / "stress_predictions.csv", *workers)
    run("supplement.py", followup, demo)
    run("demo_evidence.py", "--results", primary, "--out", demo)
    run("siren_example.py", "--out", demo / "siren_example.json")

    extra = ROOT / "data" / "extension"
    optional = []
    if not args.rebuild_distractors:
        optional += ["--cache", extra / "distractor_fingerprints.npz"]
    if args.native_votes:
        optional += ["--native-votes", args.native_votes.resolve()]
    run(
        "catalog_extension.py",
        "--data",
        extra,
        "--config",
        config,
        "--stress",
        followup / "stress_predictions.csv",
        "--out",
        scale,
        *workers,
        *optional,
    )

    base_config = json.loads((expected / "primary" / "config.json").read_text())
    actual_config = json.loads(config.read_text())
    for field in ("dev_grid", "selected"):
        require(base_config[field] == actual_config[field], f"Changed tuning results: {field}")

    with (expected / "primary" / "predictions.csv").open() as original, (
        primary / "predictions.csv"
    ).open() as rerun:
        for row_num, (a, b) in enumerate(
            zip(csv.DictReader(original), csv.DictReader(rerun), strict=True), start=1
        ):
            a.pop("query_ms")
            b.pop("query_ms")
            require(a == b, f"Primary prediction differs at row {row_num}")

    for folder in (followup, scale):
        for snapshot in (expected / folder.name).glob("*"):
            require(
                (folder / snapshot.name).read_bytes() == snapshot.read_bytes(),
                f"Result differs: {folder.name}/{snapshot.name}",
            )

    for name in (
        "demo_details.json",
        "offset_votes.csv",
        "ECE5415_Classroom_Demo.wav",
        "siren_example.json",
    ):
        require(
            (demo / name).read_bytes() == (ROOT / "demo" / name).read_bytes(),
            f"Demo output differs: {name}",
        )
    print("Reproduced the submitted results. Primary CPU timing was excluded from comparison.")


if __name__ == "__main__":
    main()
