# Music Identification in New York City Noise

Cheng Wan · Cornell Tech · ECE 5415 · Fall 2026

This course project identifies the recording and start time behind a short
noisy query. It compares averaged STFT power with fixed and adaptive peak-pair
fingerprints, then tests when agreement on an offset and local peak selection
help. The archived results include a held-out SONYC benchmark, an alignment
stress test and offset ablation, and a second noise source (ESC-50).

## Start here

[Download the complete code and results bundle](./ECE5415_GitHub_Repo.zip).
It includes the implementation, archived results, source manifests, and attribution. Download the Canvas submission for the source audio and cached distractor fingerprints.

- `code/benchmark.py`: STFT, spectrum baseline, peak selection, and voting.
- `code/run_all.py`: reruns the submitted experiments and compares predictions.
- `code/offset_ablation.py`: changes the vote rule while keeping fixed fingerprints.
- `code/catalog_extension.py`: adds distractors and substitutes ESC-50 backgrounds.
- `code/report_figures.py`: rebuilds the redesigned figures from archived inputs.
- In the ZIP, `results/`: per-query predictions and summary tables; these are viewable without audio.
- In the ZIP, `data/`: source manifests and credits. No audio or model checkpoint is hosted here.

## Reproduce the experiments

The separate course submission ZIP has the input audio and the fingerprint
cache for the 450 added distractors. Copy its `data/` directory and
`demo/ECE5415_Classroom_Demo.wav` into this repository, merging the supplied
directories. Use the included data manifests to identify each source clip.

Install Python 3.11 or 3.12 and FFmpeg (including ffprobe), then run:

```sh
python -m pip install -r requirements.txt
python code/run_all.py --workers 4 --out reproduced
python code/report_figures.py
python code/extra_figures.py
```

Use `--workers 1` on Windows or when running with limited memory.
The runner checks the archived outputs except for primary-run CPU timings.

## Data sources

Music: [FMA-Small](https://github.com/mdeff/fma). Primary environmental noise:
[SONYC-UST](https://zenodo.org/records/3966543). Alternate test noise:
[ESC-50](https://github.com/karolpiczak/ESC-50). Per-file attribution and licenses
are in `data/ATTRIBUTION.md` and the manifests. Upstream terms still apply.

ChatGPT assisted with parts of implementation, analysis, and editing.
