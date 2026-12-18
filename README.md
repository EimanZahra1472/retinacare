# RetinaCare: multi-label retinal disease recognition

CS320 Artificial Neural Networks & Deep Learning (NUST SEECS, Fall 2026) project by Eiman Zahra
and Fatima Ahmad. **Academic and educational use only. Not a diagnosis.**

Dataset: MedIMeta `fundus` (derived from RFMiD), 3,200 images (1,920 / 640 / 640), 45 labels.

## Setup (laptop, CPU)
```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps
```

## Data (not in the repo)
Download `fundus.zip` (609 MB, md5 `e3ef6be180ec9583889d7ad8823e6eee`) from
https://zenodo.org/records/7884735 and extract it so that `data/fundus/info.yaml` exists, or run
`python scripts/prepare_data.py --zip-cache data/raw --work-dir data`.
On a slow connection, `python scripts/fetch_partial_dataset.py` gets only the label files and a few
images, which is enough for the tests.

## Status
Training, evaluation and the web app are in progress. The results table will be filled from saved
run files. Not run yet.
