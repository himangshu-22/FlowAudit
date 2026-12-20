"""python train.py for demo, or python train.py --raw PATH for CICIDS2017."""

import argparse, json, joblib
from pathlib import Path
import numpy as np
import pandas as pd
from engine import RAW, groups, fit, monitor, score, report

ROOT = Path(__file__).resolve().parent
DEFAULT = Path.home() / "Desktop" / "NAD" / "Data" / "Raw"


def read_day(root, day):
    paths = [
        p
        for p in root.glob("*.csv")
        if p.name.lower().startswith(day + "-workinghours.pcap_iscx")
    ]
    if len(paths) != 1:
        raise ValueError(
            f"Expected one {day} CSV directly inside {root}. Found {paths}"
        )
    d = pd.read_csv(
        paths[0],
        encoding="latin1",
        usecols=lambda c: c.strip() in RAW + ["Label"],
        low_memory=False,
    )
    d.columns = d.columns.str.strip()
    before = len(d)
    d = d.dropna(subset=["Label"]).copy()
    d["Label"] = d.Label.str.strip().str.upper().str.replace("\x96", "-", regex=False)
    x = d[RAW].apply(pd.to_numeric, errors="coerce").astype(float)
    good = np.isfinite(x).all(axis=1) & (x >= 0).all(axis=1) & d.Label.ne("")
    d = x.assign(Label=d.Label)[good].reset_index(drop=True)
    print(day, "kept", len(d), "of", before, flush=True)
    return d


def demo():
    rng = np.random.default_rng(22)

    def rows(n, label="BENIGN", shift=0):
        z = rng.normal(shift, 1, n)
        a = rng.lognormal(11 - z * 0.4, 0.9)
        f = rng.poisson(np.exp(2 + z * 0.38)) + 1
        b = rng.poisson(np.exp(2 - z * 0.25))
        u = f * rng.lognormal(4.2 + shift * 0.18, 0.4, n)
        v = b * rng.lognormal(5.6, 0.55, n)
        return pd.DataFrame(
            dict(zip(RAW, [a, f, b, u, v, a / (f + b), (u + v) / (f + b)]))
        ).assign(Label=label)

    def mix(*parts):
        return pd.concat(parts).sample(frac=1, random_state=41).reset_index(drop=True)

    return (
        rows(12000),
        mix(rows(9000), rows(1200, "A", 3), rows(1100, "B", -3)),
        pd.concat(
            [rows(3000), rows(4000, shift=0.8), mix(rows(3000), rows(1200, "C", 2.3))],
            ignore_index=True,
        ),
    )


def run(days, out, source, trees):
    mon, tue, wed = days
    if set(mon.Label) != {"BENIGN"}:
        raise ValueError("Expected benign Monday only")
    # Identical numeric inputs stay together, even across files.
    h1, h2, h3 = map(groups, days)
    normal = mon[h1 % 5 != 0]
    cal = mon[h1 % 5 == 0]
    unique2 = ~np.isin(h2, h1)
    known = tue[unique2 & (h2 % 5 != 0)]
    validation = tue[unique2 & (h2 % 5 == 0)]
    external = wed[~np.isin(h3, np.concatenate([h1, h2]))]
    if (
        min(map(len, [cal, normal, known, validation, external])) < 10
        or known.Label.nunique() < 2
    ):
        raise ValueError("Insufficient independent groups or training labels")
    print("Fitting forests...", flush=True)
    bundle = fit(normal, known, cal, trees)
    out.mkdir(exist_ok=True, parents=True)
    rows, detail = [], []
    meta = dict(
        source=source,
        trees=trees,
        normal=len(normal),
        calibration=len(cal),
        known=len(known),
        classes=bundle["rf"].classes_.tolist(),
        threshold=bundle["threshold"],
        excluded_tuesday=int((~unique2).sum()),
        excluded_wednesday=len(wed) - len(external),
        streams={},
    )
    for name, d in [("Validation", validation), ("Held out", external)]:
        print(name, len(d), flush=True)
        m = monitor(bundle)
        pred = score(bundle, d, m)
        y = d.Label.to_numpy()
        r, b = report(y, pred, name)
        rows.extend(r)
        detail.extend(b)
        meta["streams"][name] = dict(
            rows=len(d),
            drifts=m.drift_events,
            updates=m.threshold_updates,
            final=m.threshold,
            new_labels=sorted(set(y) - set(meta["classes"])),
        )
        pred.insert(0, "actual", y)
        pred.to_csv(out / (name.replace(" ", "_") + ".csv"), index=False)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "labels.csv", index=False)
    joblib.dump(bundle, out / "local.joblib", compress=2)
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("Saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", nargs="?", const=DEFAULT, type=Path)
    args = p.parse_args()
    if args.raw:
        run(
            [read_day(args.raw, i) for i in ["monday", "tuesday", "wednesday"]],
            ROOT / "runs" / "CICIDS2017",
            "CICIDS2017",
            120,
        )
    else:
        run(demo(), ROOT / "runs" / "Demo", "Synthetic demo", 60)
