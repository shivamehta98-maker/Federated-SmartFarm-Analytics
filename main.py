from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from smartfarmnet.data import load_or_synthesize_csv, preprocess_tabular
from smartfarmnet.reported_results import run_reported_results
from smartfarmnet.train_federated import run_federated_training
from smartfarmnet.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SmartFarmNet runnable reference")
    p.add_argument("--mode", choices=["reported", "train"], default="reported")
    p.add_argument("--config", default=str(Path("configs") / "default.yaml"))
    p.add_argument("--data_csv", default=None, help="Local path to crop yield CSV (optional)")
    p.add_argument("--outdir", default="outputs")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path(__file__).resolve().parent / config_path).resolve()

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg.get("seed", 42)))

    if args.mode == "reported":
        run_reported_results(outdir)
        print(f"Saved reported tables/figures to: {outdir.resolve()}")
        return

    df, source = load_or_synthesize_csv(args.data_csv, seed=int(cfg.get("seed", 42)))
    bundle = preprocess_tabular(df, seed=int(cfg.get("seed", 42)))

    model_cfg = cfg.get("model", {})
    prune_cfg = cfg.get("pruning", {})
    agg_cfg = cfg.get("aggregation", {})

    _, hist, masks = run_federated_training(
        bundle=bundle,
        outdir=outdir,
        num_clients=int(cfg.get("num_clients", 20)),
        rounds=int(cfg.get("rounds", 40)),
        local_epochs=int(cfg.get("local_epochs", 2)),
        batch_size=int(cfg.get("batch_size", 256)),
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-2)),
        non_iid_alpha=float(cfg.get("non_iid_alpha", 0.3)),
        d_model=int(model_cfg.get("d_model", 64)),
        n_heads=int(model_cfg.get("n_heads", 4)),
        n_layers=int(model_cfg.get("n_layers", 2)),
        dim_ff=int(model_cfg.get("dim_ff", 128)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        head_prune_ratio=float(prune_cfg.get("head_prune_ratio", 0.5)),
        ffn_prune_ratio=float(prune_cfg.get("ffn_prune_ratio", 0.5)),
        aggregation_method=str(agg_cfg.get("method", "pruned_ecw")),
        device=args.device,
    )

    print(f"Training source: {source}")
    print(f"Completed {len(hist.rounds)} rounds. Final accuracy={hist.global_accuracy[-1]:.4f}, RMSE={hist.global_rmse[-1]:.4f}")
    print(f"Structured sparsity (heads+neurons): {masks.sparsity:.3f}")
    print(f"Saved artifacts to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
