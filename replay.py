"""Append synthetic CSV records only. No packets or network connections."""

from train import demo, ROOT, RAW
import time

if __name__ == "__main__":
    target = ROOT / "demo_stream.csv"
    data = demo()[2][RAW]
    data.iloc[:100].to_csv(target, index=False)
    input(
        "Select Live replay in the Demo dashboard. When 100 rows appear, press Enter here once."
    )
    for pos in range(100, len(data), 300):
        batch = data.iloc[pos : pos + 300]
        batch.to_csv(target, index=False, mode="a", header=False)
        print(pos + len(batch), "rows", flush=True)
        time.sleep(2)
