# saccade-benchmark

[![CI](https://github.com/raman-dewan/saccade-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/raman-dewan/saccade-benchmark/actions/workflows/ci.yml)

Benchmarking saccade/fixation detection algorithms against expert human labels (Lund2013), and testing
whether temporal filtering (Savitzky–Golay vs Kalman + RTS smoother) helps on noisy or low-rate eye
tracking. **Work in progress** — the full write-up arrives with v1.0.0.

```bash
conda env create -f environment.yml && conda activate saccade-benchmark
python scripts/download_data.py   # fetches Lund2013 into data/ (git-ignored, GPL-3.0 data)
python scripts/run_benchmark.py   # writes results/*.csv and figures/*.png
pytest
```

License: MIT (code). The Lund2013 dataset is GPL-3.0 and is not redistributed here.
