from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROBES = (("Q4_K_M", "T1", "L"), ("Q4_K_M", "T4", "G-lenient"))
FEATURES = {
    "margin": ["margin"],
    "paired_z": ["paired_z"],
    "probe": ["margin", "paired_z", "sensitivity", "min_probe_z", "same_family", "size_gap"],
}


def predictor_rows(benchmark, models, contexts, reference, results, registry, replicate=0):
    if any(probe not in contexts for probe in PROBES):
        return []
    n = results["bootstrap_weights"].shape[-1]
    probes = [reference, *(contexts.index(probe) for probe in PROBES)]
    wins, losses = (results[key][replicate] for key in ("wins", "losses"))
    margins = (wins - losses) / n
    se = np.sqrt(np.maximum(0, (wins + losses) / n - margins**2) / max(1, n - 1))
    z = margins / np.maximum(se, 1 / n)
    direction = results["pair_direction"][replicate]
    rows = []
    for pair, (left, right) in enumerate(combinations(models, 2)):
        sign = direction[reference, pair]
        if not sign:
            continue
        a, b = registry[left], registry[right]
        for index, context in enumerate(contexts):
            if index in probes:
                continue
            rows.append(
                {
                    "benchmark": benchmark,
                    "pair": (left, right),
                    "context": context,
                    "reversal": int(direction[index, pair] == -sign),
                    "margin": abs(margins[reference, pair]),
                    "paired_z": abs(z[reference, pair]),
                    "sensitivity": np.std(margins[probes, pair]),
                    "min_probe_z": min(z[probes[1:], pair] * sign),
                    "same_family": int(a["family"] == b["family"]),
                    "size_gap": abs(np.log(a["parameters_b"] / b["parameters_b"])),
                }
            )
    return rows


def evaluate_predictor(rows):
    if not rows:
        return []
    data = pd.DataFrame(rows)
    benchmarks = sorted(data["benchmark"].unique())
    outcomes = []
    for benchmark in benchmarks:
        train, test = data[data.benchmark != benchmark], data[data.benchmark == benchmark]
        if not len(train):
            continue
        y_train, y_test = train.reversal, test.reversal
        for name in ("base_rate", "ci_overlap", *FEATURES):
            score = np.full(len(test), y_train.mean())
            chosen_c = None
            if name in FEATURES and y_train.nunique() == 2:
                columns = FEATURES[name]
                candidates = [(0.25, []), (1.0, []), (4.0, [])]
                for c, loss in candidates:
                    for earlier in sorted(train.benchmark.unique()):
                        fit = train[train.benchmark != earlier]
                        val = train[train.benchmark == earlier]
                        if fit.reversal.nunique() < 2 or val.reversal.nunique() < 2:
                            continue
                        model = make_pipeline(StandardScaler(), LogisticRegression(C=c))
                        model.fit(fit[columns], fit.reversal)
                        pred = model.predict_proba(val[columns])[:, 1]
                        loss.append(brier_score_loss(val.reversal, pred))
                viable = [(np.mean(loss), c) for c, loss in candidates if loss]
                chosen_c = min(viable)[1] if viable else 1.0
                model = make_pipeline(StandardScaler(), LogisticRegression(C=chosen_c))
                model.fit(train[columns], y_train)
                score = model.predict_proba(test[columns])[:, 1]
            enough = y_test.nunique() == 2 and y_train.nunique() == 2
            outcomes.append(
                {
                    "fold": benchmark,
                    "model": name,
                    "n_test": len(test),
                    "positives": int(y_test.sum()),
                    "regularization_c": chosen_c,
                    "auroc": roc_auc_score(y_test, score) if enough else np.nan,
                    "auprc": average_precision_score(y_test, score) if enough else np.nan,
                    "brier": brier_score_loss(y_test, score),
                }
            )
    return outcomes
