#!/usr/bin/env python3
"""Train the small ontology-guided neural model for vasculitis mortality.

The model (``models.ontology_small``) is a compact tabular neural network whose
internal structure follows a small clinical ontology tree. It is trained on a
Top-5 feature subset of the vasculitis dataset to predict the mortality outcome
(``Zgon``).

The script performs a stratified train/validation/test split, imputes and scales
the features, trains with early stopping, evaluates on the held-out test set, and
saves both a self-contained model artifact (``.joblib``) and a JSON training
report.

This script lives in ``scripts/`` and resolves all paths relative to the
repository root (its parent directory)::

    <repo_root>/
    |-- models/ontology_small.py         # model definition (required)
    |-- data/dane_med6P_SEL.csv           # dataset (required)
    |-- ontology_small.json               # hyper-parameter config (optional)
    |-- mapping/ontology_small.json       # ontology tree (metadata)
    |-- weights/                          # trained artifact + report (output)
    `-- scripts/train_ontology_small.py   # this file

Example (run from the repository root)::

    python scripts/train_ontology_small.py
"""
import argparse
import copy
import json
import os
import random
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.ontology_small import Model as OntologySmallModel


# Curated Top-5 feature subset the model is trained on (ontology leaf order).
PROFILE_NAME = "high_auc"
SELECTED_FEATURES = [
    "Czas_Sterydow",
    "Manifestacja_Pokarmowy",
    "Plazmaferezy",
    "Powiklania_Serce/pluca",
    "Zaostrz_Wymagajace_OIT",
]

# Fallback hyper-parameters used when no config JSON is supplied. Values loaded
# from --config override these keys.
DEFAULT_CONFIG = {
    "hidden_dim": 96,
    "dropout": 0.2,
    "lr": 8e-4,
    "weight_decay": 5e-3,
    "mixup_alpha": 0.2,
    "rank_weight": 0.15,
    "rank_margin": 0.1,
    "token_dim": 8,
    "focal_gamma": 2.0,
    "focal_alpha": 0.75,
    "sparsity_weight": 0.05,
    "branch_head_weight": 0.1,
    "mlp_layers": 2,
    "deterministic": True,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ontology_small on Top-5 vasculitis features.")
    parser.add_argument("--data", default="data/dane_med6P_SEL.csv", help="Path to input CSV file.")
    parser.add_argument("--sep", default="|", help="CSV separator.")
    parser.add_argument("--config", default="ontology_small.json", help="Path to hyper-parameter config JSON.")
    parser.add_argument(
        "--ontology",
        default="mapping/ontology_small.json",
        help="Path to the ontology tree JSON (metadata).",
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--epochs", type=int, default=80, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience.")
    parser.add_argument(
        "--monitor",
        choices=["val_auc", "val_loss"],
        default="val_loss",
        help="Metric used for best checkpoint selection and early stopping.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0005,
        help="Minimum improvement required on monitored metric.",
    )
    parser.add_argument(
        "--model-out",
        default="weights/ontology_small.joblib",
        help="Output path for trained model artifact.",
    )
    parser.add_argument(
        "--report-out",
        default="weights/ontology_small_report.json",
        help="Output path for training report JSON.",
    )
    return parser.parse_args()


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _load_config(config_path: str, random_state: int, epochs: int, batch_size: int) -> dict:
    config = dict(DEFAULT_CONFIG)

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        config.update({k: v for k, v in loaded.items() if k != "seed"})
        loaded_seed = loaded.get("seed", random_state)
        if isinstance(loaded_seed, list) and loaded_seed:
            random_state = int(loaded_seed[0])
        elif isinstance(loaded_seed, int):
            random_state = loaded_seed

    config["seed"] = int(random_state)
    config["epochs"] = int(epochs)
    config["batch_size"] = int(batch_size)
    return config


def _to_tensor_ds(x: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )


def _state_dict_to_cpu(state_dict: dict) -> dict:
    return {k: v.detach().cpu() for k, v in state_dict.items()}


def _set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def _resolve_in_path(path_value: str) -> str:
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(PROJECT_ROOT, path_value)


def _resolve_out_path(path_value: str) -> str:
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(PROJECT_ROOT, path_value)


def _train_epoch(model, loader, optimizer, device):
    model.train()
    losses = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        y_float = y.float().view(-1)

        alpha = float(model.config.get("mixup_alpha", 0.2))
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
            index = torch.randperm(x.size(0), device=device)

            mixed_x = lam * x + (1 - lam) * x[index, :]
            y_a, y_b = y_float, y_float[index]

            logits, _, extras = model(mixed_x, return_aux=True)
            logits = logits.view(-1)
            main_loss = lam * model._focal_loss(logits, y_a) + (1 - lam) * model._focal_loss(logits, y_b)
        else:
            logits, _, extras = model(x, return_aux=True)
            logits = logits.view(-1)
            main_loss = model._focal_loss(logits, y_float)

        rank_loss = model._pairwise_auc_loss(logits, y_float)
        sparsity_weight = float(model.config.get("sparsity_weight", 0.05))
        total_loss = main_loss + model.rank_weight * rank_loss + sparsity_weight * extras["mask_mean"]

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(float(total_loss.detach().cpu()))

    return float(np.mean(losses)) if losses else float("inf")


def _validate_epoch(model, loader, device):
    model.eval()
    losses = []
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            y_float = y.float().view(-1)

            logits, extras = model(x, return_aux=False)
            logits = logits.view(-1)

            val_loss = model._focal_loss(logits, y_float) + model.rank_weight * model._pairwise_auc_loss(logits, y_float)
            losses.append(float(val_loss.detach().cpu()))

            probs = torch.sigmoid(logits).detach().cpu().numpy()
            targets = y.detach().cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets)

    if all_probs:
        probs_np = np.concatenate(all_probs)
        targets_np = np.concatenate(all_targets)
        try:
            auc = float(roc_auc_score(targets_np, probs_np))
        except ValueError:
            auc = 0.5
    else:
        auc = 0.5

    val_loss_mean = float(np.mean(losses)) if losses else float("inf")
    return val_loss_mean, auc


def main() -> None:
    args = parse_args()

    data_path = _resolve_in_path(args.data)
    config_path = _resolve_in_path(args.config)
    ontology_path = _resolve_in_path(args.ontology)
    model_out_path = _resolve_out_path(args.model_out)
    report_out_path = _resolve_out_path(args.report_out)

    with open(ontology_path, "r", encoding="utf-8") as f:
        ontology_small = json.load(f)
    if not isinstance(ontology_small, dict) or "children" not in ontology_small:
        raise ValueError("Invalid ontology_small JSON structure.")

    config = _load_config(config_path, args.random_state, args.epochs, args.batch_size)
    config["ontology_profile"] = PROFILE_NAME
    deterministic_mode = bool(config.get("deterministic", True))
    _set_seed(int(config["seed"]), deterministic=deterministic_mode)

    df = pd.read_csv(data_path, sep=args.sep)
    df = _clean_columns(df)

    if df.shape[1] < 3:
        raise ValueError("Dataset should contain id, features and target columns.")

    target_col = df.columns[-1]
    X_all = _clean_columns(df.iloc[:, 1:-1])
    y = df[target_col].astype(int).to_numpy()

    selected_features = list(SELECTED_FEATURES)
    missing = [c for c in selected_features if c not in X_all.columns]
    if missing:
        raise ValueError(f"Missing required Top-5 features in dataset: {missing}")

    X = X_all[selected_features].copy()

    idx_all = np.arange(len(df))
    idx_train_val, idx_test, y_train_val, y_test = train_test_split(
        idx_all,
        y,
        test_size=0.2,
        stratify=y,
        random_state=int(config["seed"]),
    )

    idx_train, idx_val, y_train, y_val = train_test_split(
        idx_train_val,
        y_train_val,
        test_size=0.15,
        stratify=y_train_val,
        random_state=int(config["seed"]),
    )

    X_train_raw = X.iloc[idx_train].to_numpy()
    X_val_raw = X.iloc[idx_val].to_numpy()
    X_test_raw = X.iloc[idx_test].to_numpy()

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw))
    X_val = scaler.transform(imputer.transform(X_val_raw))
    X_test = scaler.transform(imputer.transform(X_test_raw))

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    config["pos_weight"] = float(n_neg / n_pos) if n_pos > 0 else 1.0

    model = OntologySmallModel(
        input_dim=X_train.shape[1],
        ontology_map={},
        config=config,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = DataLoader(
        _to_tensor_ds(X_train, y_train),
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    val_loader = DataLoader(
        _to_tensor_ds(X_val, y_val),
        batch_size=max(1, len(y_val)),
        shuffle=False,
        num_workers=0,
    )

    optim_bundle = model.configure_optimizers()
    optimizer = optim_bundle["optimizer"] if isinstance(optim_bundle, dict) else optim_bundle
    scheduler = None
    if isinstance(optim_bundle, dict):
        scheduler_cfg = optim_bundle.get("lr_scheduler")
        if isinstance(scheduler_cfg, dict):
            scheduler = scheduler_cfg.get("scheduler")

    if args.monitor == "val_auc":
        best_score = float("-inf")
    else:
        best_score = float("inf")

    best_val_loss = float("inf")
    best_val_auc = 0.5
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve_epochs = 0

    for epoch in range(int(config["epochs"])):
        train_loss = _train_epoch(model, train_loader, optimizer, device)
        val_loss, val_auc = _validate_epoch(model, val_loader, device)

        if scheduler is not None:
            scheduler.step()

        print(
            f"Epoch {epoch + 1:03d}/{int(config['epochs'])} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_auc={val_auc:.4f}"
        )

        if args.monitor == "val_auc":
            score = val_auc
            improved = score > (best_score + args.min_delta)
        else:
            score = val_loss
            improved = score < (best_score - args.min_delta)

        if improved:
            best_score = score
            best_val_loss = val_loss
            best_val_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= int(args.patience):
                print(
                    f"Early stopping at epoch {epoch + 1} (best epoch: {best_epoch}, "
                    f"monitor={args.monitor}, best_score={best_score:.4f})."
                )
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        x_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
        logits = model(x_test_t)
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = torch.sigmoid(logits.view(-1)).cpu().numpy()

    preds = (probs >= 0.5).astype(int)

    metrics = {
        "auc": float(roc_auc_score(y_test, probs)),
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
    }

    artifact = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": "ontology_small",
        "data_path": args.data,
        "target_col": target_col,
        "selected_features": selected_features,
        "threshold": 0.5,
        "random_state": int(config["seed"]),
        "train_indices": idx_train.tolist(),
        "val_indices": idx_val.tolist(),
        "test_indices": idx_test.tolist(),
        "metrics": metrics,
        "imputer": imputer,
        "scaler": scaler,
        "model_config": config,
        "ontology_small_path": args.ontology,
        "ontology_small": ontology_small,
        "feature_profile": PROFILE_NAME,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_auc": best_val_auc,
        "monitor": args.monitor,
        "best_monitor_score": best_score,
        "model_state_dict": _state_dict_to_cpu(model.state_dict()),
    }

    report = {
        "created_at": artifact["created_at"],
        "model_name": artifact["model_name"],
        "data_path": artifact["data_path"],
        "target_col": artifact["target_col"],
        "selected_features": selected_features,
        "ontology_small_path": args.ontology,
        "ontology_small": ontology_small,
        "feature_profile": PROFILE_NAME,
        "metrics": metrics,
        "config": config,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_auc": best_val_auc,
        "monitor": args.monitor,
        "best_monitor_score": best_score,
    }

    model_parent = os.path.dirname(model_out_path)
    report_parent = os.path.dirname(report_out_path)
    if model_parent:
        os.makedirs(model_parent, exist_ok=True)
    if report_parent:
        os.makedirs(report_parent, exist_ok=True)

    joblib.dump(artifact, model_out_path)
    with open(report_out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== TRAINING FINISHED (ONTOLOGY_SMALL TOP-5) ===")
    print("Target:", target_col)
    print("Selected features:")
    for i, feat in enumerate(selected_features, start=1):
        print(f"  {i}. {feat}")
    print("Feature profile:", PROFILE_NAME)
    print("Ontology:", ontology_path)
    print("Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    print("Artifact saved to:", model_out_path)
    print("Report saved to:", report_out_path)


if __name__ == "__main__":
    main()
