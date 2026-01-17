# SmartFarmNet (Reference Code)

Runnable reference code for the paper:
**SmartFarmNet: Pruned Vision Transformers for Low-Bandwidth Federated Soybean Yield Prediction**.

## What’s inside
- `main.py`: single entrypoint
- `smartfarmnet/reported_results.py`: reproduces the manuscript’s *reported* tables/plots **without needing the dataset**
- `smartfarmnet/train_federated.py`: optional federated training if you supply the Kaggle CSV locally

## Install
```bash
pip install -r requirements.txt
```

## Run (paper-reported results)
```bash
python main.py --mode reported --outdir outputs
```
This writes figures (PNG) and tables (CSV/MD) into `outputs/`.

## Run (optional training)
1) Download the Kaggle dataset locally and point to the CSV.
2) Then run:
```bash
python main.py --mode train --data /path/to/crop_yield.csv --outdir outputs
```

> Note: exact reproduction of paper metrics depends on dataset version, preprocessing, hardware, and random seeds.

## Install
pip install -r requirements.txt

## Run (paper-reported results)
python main.py --mode reported --outdir outputs

## Run (training, if you have the dataset locally)
python main.py --mode train --data_csv /path/to/crop_yield.csv --outdir outputs

Notes:
- The `reported` mode recreates figures/tables from the manuscript’s reported values.
- The `train` mode is a lightweight FL simulation; your exact numbers may differ due to dataset splits/hyperparameters.

Notes:
- `reported` mode recreates figures/tables from the manuscript’s reported values.
- `train` mode depends on dataset splits/hyperparameters, so numbers may differ.
