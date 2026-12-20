# FlowAudit

**Does adding an anomaly detector help a supervised network classifier?** FlowAudit measures how many extra labelled attacks it catches and how many extra false alarms it produces. It compares five decisions on the same records and displays per-class results and drift events.

Python · scikit-learn · River ADWIN · Streamlit · Plotly

![FlowAudit evaluation on 500,196 CICIDS2017 flows](screenshots/dashboard.webp)

## CICIDS2017 results

On 500,196 retained Wednesday flows, the static hybrid detected 16 more attack flows than Isolation Forest alone and produced 9 more false alarms. Both models scored 89.66% F1 to two decimal places. Isolation Forest alone is a reasonable simpler choice for this split.

| Detector | Attack flows flagged | False alarms | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 16 | 9 | 64.00% | 0.01% | 0.02% | <0.01% |
| Isolation Forest | 169,455 | 14,323 | 92.21% | 87.25% | 89.66% | 4.68% |
| Adaptive IF | 163,473 | 11,930 | 93.20% | 84.17% | 88.46% | 3.90% |
| Hybrid static | 169,471 | 14,332 | 92.20% | 87.26% | 89.66% | 4.68% |
| Hybrid adaptive | 163,489 | 11,939 | 93.19% | 84.18% | 88.46% | 3.90% |

These figures come from the local CICIDS2017 run. The adaptive hybrid prevented 2,393 false alarms but missed 5,982 additional attack flows compared with the static hybrid. CSV chronology was unverified, so this is an offline comparison in file order. Tuesday validation and the Wednesday transfer test answer different questions. Random Forest reached 99.43% F1 on Tuesday validation but only 0.02% on Wednesday.

### Detection by attack label

| Wednesday attack label | Flows | Static recall | Adaptive recall |
|---|---:|---:|---:|
| DoS GoldenEye | 10,247 | 67.42% | 64.85% |
| DoS Hulk | 172,674 | 90.01% | 89.51% |
| DoS SlowHTTPTest | 5,493 | 75.91% | 14.82% |
| DoS Slowloris | 5,789 | 50.98% | 25.19% |
| Heartbleed | 11 | 100.00% | 100.00% |

Hulk accounted for about 89% of the attack flows. With equal weight per attack label, static recall was 76.87% and adaptive recall was 58.87%. The largest drop was on SlowHTTPTest, where the adaptive threshold missed 3,356 more attack flows. Heartbleed had just 11 examples. Recall here measures any alert on a labelled flow. It does not establish correct classification of the attack type.

## Dashboard walkthrough

These five screenshots show the local CICIDS2017 experiment. The first four show the static hybrid. The drift monitor always reports the adaptive branch.

### Compare five detectors and inspect errors

![F1 scores and confusion matrix](screenshots/model-comparison.webp)

### Compare detected and missed flows

![Static hybrid recall across five attack categories](screenshots/attack-detection.webp)

### Inspect individual anomaly scores

![Isolation Forest scores and static cutoff](screenshots/anomaly-scores.webp)

### Follow threshold changes

ADWIN signalled 258 changes in anomaly scores. The threshold changed 32 times, starting at 0.51944 and ending at 0.50056. The horizontal axis uses CSV row order. Drift signals alone cannot identify what caused a change.

![Adaptive threshold and drift signals](screenshots/drift-monitor.webp)

## Run the demo on Windows

Use 64-bit Python 3.12 and an internet connection for installation. Extract everything first. Double-click **START_DEMO.cmd** in the folder containing app.py. It creates a local environment, installs dependencies, runs the synthetic experiment and launches the dashboard on localhost. Keep the CMD window open. If a previous real run exists, choose Demo in the dataset selector.

Equivalent CMD commands from that folder:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python train.py
python -m unittest -v
python -m streamlit run app.py
```

Use Ctrl+C to stop Streamlit. Later, activate the environment and run the last command to reopen saved results. Each training command replaces only its own run in this project's runs folder. Stop the dashboard before retraining. Only load local.joblib files you trained yourself. The ZIP intentionally excludes trained models, datasets and virtual environments.

## Reproduce a live CSV replay

1. In the dashboard select **Demo** and **Live replay**.
2. Open another CMD in the same folder and run the command below.
3. Wait until 100 flows appear. Press Enter once in that second window. The counter should reach 11,200 in about 75 seconds.

```cmd
.venv\Scripts\python.exe replay.py
```

The script rewrites demo_stream.csv with synthetic rows. It sends no packets. The dashboard reads complete newline-terminated records every three seconds, scores only appended rows and resets when the previous byte prefix changes. Use Reset and reread for identical replacements. It rereads the entire file to check the prefix, so use small local CSVs. Live counters belong to one session. The download covers the last 2,000 rows.

![Synthetic replay](docs/replay.png)

## CICIDS2017 experiment

From CMD inside this project, after the demo setup, run:

```cmd
.venv\Scripts\python.exe train.py --raw "%USERPROFILE%\Desktop\NAD\Data\Raw"
.venv\Scripts\python.exe -m streamlit run app.py
```

Use the folder containing these three uncompressed machine-learning CSVs, directly under Raw. Matching is case insensitive. Replace the folder argument if needed.

- Monday-WorkingHours.pcap_ISCX.csv
- Tuesday-WorkingHours.pcap_ISCX.csv
- Wednesday-workingHours.pcap_ISCX.csv

Use the [CICIDS2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html) under its applicable terms. The repository includes no third-party traffic. Select **CICIDS2017** after training. Wednesday should remain untouched during model selection. Once you use its results to adjust the method, choose a fresh independent test for any new claim.

For local monitoring with the real model, supply an authorized, append-only flows.csv alongside app.py. Match the training units and these exact headers after trimming spaces:

```text
Flow Duration,Total Fwd Packets,Total Backward Packets,Total Length of Fwd Packets,Total Length of Bwd Packets,Flow IAT Mean,Packet Length Mean
```

Offline files also require Label. Invalid numeric inputs and missing labels are filtered during training, with retained counts printed. Live scoring rejects malformed inputs. The application does not capture packets or block connections.

## Experiment design

- Seven numeric inputs plus response shares, bytes per packet in each direction and a no-response indicator. No IPs, identifiers, timestamps or labels enter either predictor.
- Monday benign input groups split about 80/20 using a deterministic feature hash. Isolation Forest fits the first group and calibrates on the other at the 97.5th percentile. The 2.5% calibration target does not guarantee that rate on another day.
- Tuesday groups overlapping Monday are excluded. Random Forest learns from Monday training groups plus about 80% of the remaining Tuesday groups. The other Tuesday groups form validation. This split is grouped, not chronological.
- Wednesday excludes matching feature groups from both earlier days. Results apply only to those retained flows. Repeats within a split remain. Related sessions and hosts may still overlap. The Method page lists exclusions and labels absent from training. Detection rates measure any alert. An unseen label cannot be identified by name by the classifier.
- Static IF compares the anomaly score to the calibration threshold. Adaptive IF starts there and passes sequential scores to ADWIN. After a drift signal, two halves of a fresh 1,000-flow window must agree before an update. Burst and alert-rate checks can veto changes. Steps are limited to 2% of the base threshold, with a 10% overall bound. These heuristics cannot verify benign traffic. Updates apply to subsequent rows.
- The two hybrids alert when either the classifier or the respective IF flags the flow. This rule cannot reduce false positives versus Random Forest alone. Prefer the simpler baseline when the extra detections do not justify the cost.
- Each split starts with a fresh monitor. CSV order is unverified. Drift counts describe input order, with no claim of chronological or operational validity. A labelled flow is the evaluation unit, not a complete incident.

## Reading results

The seeded demo uses artificial classes A and B for training and C for transfer. On the sample run below, the hybrid recovered 33 additional labelled anomalies at the cost of 199 additional false alarms. This is a software demonstration only.

| Synthetic held-out set | TP | FP | Recall | FPR | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 578 | 440 | 48.17% | 4.40% | 52.12% |
| Adaptive hybrid | 611 | 639 | 50.92% | 6.39% | 49.88% |

Each run writes metrics.csv, labels.csv, summary.json, row predictions and a local model under runs. Undefined ratios are blank. Keep raw traffic and model files private. Only publish results you have reviewed for disclosure.

## Code map

| File | Role |
|---|---|
| train.py | CSV reader, seeded demo, group exclusions and evaluation |
| engine.py | Feature contract, classifiers, fusion and metrics |
| drift.py | Adaptive detector adapted from the earlier project |
| app.py | Evaluation, live reader, report downloads |
| replay.py | Local simulation |
| test_flow.py | Schema, label isolation, chunk consistency and burst checks |
