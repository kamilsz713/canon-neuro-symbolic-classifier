#!/usr/bin/env python3
"""Step-by-step, transparent prediction for a trained ontology_small artifact.

Loads a model artifact produced by ``train_ontology_small.py`` and explains a
single patient's prediction: it prints, per feature, the raw value, the
imputation/standardisation used, and an occlusion-to-mean contribution proxy
(Delta z_i = z_full - z_with_feature_i_zeroed) that indicates how much each
Top-5 feature moves the decision logit. The final probability is obtained by
applying a sigmoid to the network logit.
"""
import argparse
import math
import os
import sys

import joblib
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step-by-step prediction for an ontology_small artifact.")
    parser.add_argument(
        "--artifact",
        default="weights/ontology_small.joblib",
        help="Path to trained ontology_small artifact.",
    )
    parser.add_argument("--data", default="data/dane_med6P_SEL.csv", help="Path to CSV file.")
    parser.add_argument("--sep", default="|", help="CSV separator.")
    parser.add_argument(
        "--record-index",
        type=int,
        default=None,
        help="Row index in the source CSV. If omitted, the first saved test index is used.",
    )
    return parser.parse_args()


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _format_float(v: float) -> str:
    return f"{v:.6f}"


def _resolve_path(path_value: str) -> str:
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(PROJECT_ROOT, path_value)


def _choose_record_index(artifact: dict, requested_index: int | None, n_rows: int) -> int:
    if requested_index is None:
        test_indices = artifact.get("test_indices", [])
        record_index = int(test_indices[0]) if test_indices else 0
    else:
        record_index = int(requested_index)

    if record_index < 0 or record_index >= n_rows:
        raise IndexError(f"record-index={record_index} outside [0, {n_rows - 1}]")
    return record_index


def _predict_ontology_small(artifact: dict, df: pd.DataFrame, record_index: int) -> None:
    import torch
    from models.ontology_small import Model as OntologySmallModel

    selected_features = artifact["selected_features"]
    target_col = artifact["target_col"]
    threshold = float(artifact.get("threshold", 0.5))

    row = df.iloc[record_index]
    x_raw_series = row[selected_features]

    imputer = artifact["imputer"]
    scaler = artifact["scaler"]
    config = artifact["model_config"]
    state_dict = artifact["model_state_dict"]

    x_raw_df = pd.DataFrame([x_raw_series], columns=selected_features)
    x_imp = imputer.transform(x_raw_df.to_numpy())
    x_std = scaler.transform(x_imp)

    model = OntologySmallModel(input_dim=x_std.shape[1], ontology_map={}, config=config)
    model.load_state_dict(state_dict)
    model.eval()

    x_tensor = torch.tensor(x_std, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x_tensor)
        if isinstance(logits, tuple):
            logits = logits[0]
        z = float(logits.view(-1)[0].item())
    p = _sigmoid(z)
    pred = int(p >= threshold)

    means = scaler.mean_
    scales = scaler.scale_
    medians = imputer.statistics_

    print("=== STEP-BY-STEP PREDICTION (ONTOLOGY_SMALL) ===")
    print("Record index:", record_index)
    if target_col in row.index:
        print("True label:", int(row[target_col]))
    print("Selected features:", ", ".join(selected_features))
    print()
    print("Formula:")
    print("  z = f_theta(x_std)")
    print("  p = 1 / (1 + exp(-z))")
    print("  contribution proxy: Delta z_i = z_full - z_(x_i -> mean_i)")
    print()
    print("Contributions (occlusion to mean):")

    for i, feat in enumerate(selected_features):
        x_std_abl = x_std.copy()
        x_std_abl[0, i] = 0.0
        with torch.no_grad():
            z_abl_tensor = model(torch.tensor(x_std_abl, dtype=torch.float32))
            if isinstance(z_abl_tensor, tuple):
                z_abl_tensor = z_abl_tensor[0]
            z_abl = float(z_abl_tensor.view(-1)[0].item())
        delta = z - z_abl

        raw_val = x_raw_series.iloc[i]
        was_imputed = pd.isna(raw_val)
        x_imp_i = float(medians[i] if was_imputed else raw_val)
        imp_note = " (imputed median)" if was_imputed else ""

        print(f"- {feat}:")
        print(f"    xi(raw)        = {_format_float(x_imp_i)}{imp_note}")
        print(f"    mean_i         = {_format_float(float(means[i]))}")
        print(f"    std_i          = {_format_float(float(scales[i]))}")
        print(f"    xi_std         = {_format_float(float(x_std[0, i]))}")
        print(f"    Delta z_i      = {_format_float(float(delta))}")

    print("\nFinal:")
    print(f"  z                = {_format_float(z)}")
    print(f"  p(sigmoid(z))    = {_format_float(p)}")
    print(f"  threshold        = {_format_float(threshold)}")
    print(f"  predicted class  = {pred}")


def main() -> None:
    args = parse_args()

    artifact_path = _resolve_path(args.artifact)
    data_path = _resolve_path(args.data)

    artifact = joblib.load(artifact_path)

    df = pd.read_csv(data_path, sep=args.sep)
    df.columns = [str(c).strip() for c in df.columns]

    record_index = _choose_record_index(artifact, args.record_index, len(df))

    if artifact.get("model_name") == "ontology_small" or "model_state_dict" in artifact:
        _predict_ontology_small(artifact, df, record_index)
        return

    raise ValueError("Unsupported artifact format. Expected an ontology_small artifact.")


if __name__ == "__main__":
    main()
