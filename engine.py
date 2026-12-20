"""Features shared by offline and stream inference. No identity or time features."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from drift import AdaptiveDetector

RAW = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow IAT Mean",
    "Packet Length Mean",
]
MODES = [
    "Random Forest",
    "Isolation Forest",
    "Adaptive IF",
    "Hybrid static",
    "Hybrid adaptive",
]


def features(frame):
    d = frame.copy(deep=False)
    d.columns = d.columns.str.strip()
    missing = set(RAW) - set(d)
    if missing or d.columns.duplicated().any():
        raise ValueError(
            f"Check duplicate headers and required columns. Missing {sorted(missing)}"
        )
    x = d[RAW].apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(x.values).all() or (x.values < 0).any():
        raise ValueError("Invalid feature values. Expected finite nonnegative numbers.")
    _, f, b, u, v, _, _ = (x[c] for c in RAW)
    x["response_share"] = b / (f + b).clip(lower=1)
    x["response_byte_share"] = v / (u + v).clip(lower=1)
    x["fwd_size"] = u / f.clip(lower=1)
    x["bwd_size"] = v / b.clip(lower=1)
    x["no_response"] = (b == 0).astype(float)
    return x


def groups(d):
    return pd.util.hash_pandas_object(features(d), index=False).to_numpy()


def fit(normal, known, cal, trees=120):
    iso = IsolationForest(
        n_estimators=trees,
        max_samples=min(8192, len(normal)),
        random_state=42,
        n_jobs=-1,
    ).fit(features(normal))
    scores = -iso.score_samples(features(cal))
    data = pd.concat([normal, known], ignore_index=True)
    rf = RandomForestClassifier(
        n_estimators=trees,
        random_state=42,
        n_jobs=-1,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
    ).fit(features(data), data.Label)
    return dict(
        rf=rf,
        iso=iso,
        threshold=float(np.quantile(scores, 0.975)),
        reference=float(np.median(scores)),
    )


def monitor(bundle):
    m = AdaptiveDetector(bundle["threshold"])
    m.reference = bundle["reference"]
    return m


def score(bundle, d, m):
    x = features(d)
    rf = bundle["rf"]
    p = rf.predict_proba(x)
    best = rf.classes_[p.argmax(axis=1)]
    known = best != "BENIGN"
    s = -bundle["iso"].score_samples(x)
    start = m.threshold
    dynamic, after, drifts, updates = m.run(s)
    static = s > bundle["threshold"]
    out = pd.DataFrame(
        dict(
            rf_class=best,
            score=s,
            cutoff=np.r_[start, after[:-1]],
            drift=drifts,
            update=updates,
        )
    )
    for name, flag in zip(
        MODES, [known, static, dynamic, known | static, known | dynamic.astype(bool)]
    ):
        out[name] = flag.astype(int)
    return out


def report(y, pred, split):
    rows, detail = [], []
    attack = y != "BENIGN"
    for mode in MODES:
        hit = pred[mode].to_numpy(bool)
        tp, fp = int(sum(hit & attack)), int(sum(hit & ~attack))
        fn, tn = int(attack.sum() - tp), int((~attack).sum() - fp)

        def div(a, b):
            return a / b if b else np.nan

        rows.append(
            dict(
                split=split,
                model=mode,
                TP=tp,
                FP=fp,
                TN=tn,
                FN=fn,
                precision=div(tp, tp + fp),
                recall=div(tp, tp + fn),
                FPR=div(fp, fp + tn),
                F1=div(2 * tp, 2 * tp + fp + fn),
                accuracy=(tp + tn) / len(y),
            )
        )
        for label in np.unique(y):
            mask = y == label
            detail.append(
                dict(
                    split=split,
                    model=mode,
                    label=label,
                    flows=int(mask.sum()),
                    alerts=int(hit[mask].sum()),
                    rate=float(hit[mask].mean()),
                    RF_exact_class=int((pred.rf_class.to_numpy()[mask] == label).sum()),
                )
            )
    return rows, detail
