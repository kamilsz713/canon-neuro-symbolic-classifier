# Ontology-guided model for vasculitis mortality (Top-5 features)

Scripts, model parameters, and configuration for the worked example presented in
**Section 4 (Case Study)** of the associated article. The model is a compact
ontology-guided neural network for tabular data: its internal structure follows a
small clinical ontology tree, and it predicts the binary mortality outcome
(`Zgon`) from five clinical features.

This model was trained specifically to illustrate the Case Study — its metrics
are **not** reported as results in the article. The trained parameters (complete
weight matrices `W` and bias vectors `b`) are committed under
[`weights/`](weights/), so the example can be inspected and reproduced without
retraining.

## Requirements

- **Python 3.12** (3.10+ should work).
- Python packages (exact versions used for the published run, see
  [`requirements.txt`](requirements.txt)):

  | Package | Version |
  |---------|---------|
  | numpy | 2.4.6 |
  | pandas | 2.3.3 |
  | scikit-learn | 1.7.2 |
  | torch | 2.9.1 |
  | joblib | 1.5.2 |

Training runs on CPU in well under a minute; a CUDA GPU is used automatically if
available.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Replication

Run every command from the **repository root**.

Reproduce the trained model and its evaluation from scratch:

```bash
python scripts/train_ontology_small.py
```

This performs a fixed-seed, stratified train / validation / test split
(68 / 12 / 20 %), median imputation, standard scaling, and trains with early
stopping. It overwrites [`weights/ontology_small.joblib`](weights/) (the model
artifact: weights, preprocessing objects, split indices, config, metrics) and
[`weights/ontology_small_report.json`](weights/) (a human-readable report).

Reproduce the transparent, per-patient decision breakdown for one record:

```bash
python scripts/predict_step_by_step.py --record-index 0
```

If `--record-index` is omitted, the first held-out test record stored in the
artifact is used.

### Expected result

Training is deterministic (fixed seed + `torch` deterministic mode). Running it
reproduces the following held-out **test-set** metrics exactly — use them to
confirm your environment replicates the reference run. These figures are the
Case Study illustration and are not reported as results in the article:

| Metric | Value |
|--------|-------|
| AUC | 0.9397 |
| Accuracy | 0.9235 |
| Precision | 0.8636 |
| Recall | 0.6552 |
| F1 | 0.7451 |

Training early-stops around epoch 22 (best epoch 10, monitored on validation
loss). `predict_step_by_step.py` prints, per feature, the raw value, the
imputation/standardisation applied, and an occlusion-to-mean contribution proxy
(`Delta z_i`) that quantifies how much the feature moves the decision logit `z`;
the final probability is `sigmoid(z)`.

## Relation to the article

This repository corresponds to the worked example in **Section 4 (Case Study)**
of the article. It does not reproduce a results table or figure from the main
experiments; it provides the exact scripts, parameters, and configuration behind
that illustrative example.

| Script | Role |
|--------|------|
| `scripts/train_ontology_small.py` | Trains the Case Study model and writes its parameters to `weights/`. |
| `scripts/predict_step_by_step.py` | Produces the transparent, per-feature single-patient decision breakdown shown in the Case Study. |

## File structure

```
.
├── README.md
├── LICENSE                         # MIT
├── CITATION.cff                    # citation metadata (Cite this repository)
├── requirements.txt                # pinned dependency versions
├── ontology_small.json             # model hyper-parameter configuration
├── scripts/
│   ├── train_ontology_small.py     # train + evaluate; writes weights/
│   └── predict_step_by_step.py     # transparent per-patient explanation
├── models/
│   └── ontology_small.py           # model definition (ontology-guided network)
├── mapping/
│   └── ontology_small.json         # ontology tree (feature → node mapping)
├── data/
│   └── dane_med6P_SEL.csv          # dataset, "|"-separated
└── weights/
    ├── ontology_small.joblib       # trained parameters (W, b) + preprocessing
    └── ontology_small_report.json  # training/evaluation report
```

## Data

[`data/dane_med6P_SEL.csv`](data/dane_med6P_SEL.csv) is a `|`-separated table of
coded vasculitis patient records. The first column is a patient code, the last
column (`Zgon`) is the mortality target, and the remaining columns are clinical
features. Column names follow the original Polish clinical terminology. The
model uses five features: `Czas_Sterydow`, `Manifestacja_Pokarmowy`,
`Plazmaferezy`, `Powiklania_Serce/pluca`, `Zaostrz_Wymagajace_OIT`.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).

## Citation

See [`CITATION.cff`](CITATION.cff). On GitHub this enables the
“Cite this repository” button; on archiving, Zenodo uses it to describe the
release.
