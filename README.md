# ML model monitoring with Datadog (localhost)

Python 3 project that trains a **RandomForestClassifier** on the **Iris** dataset, saves **`model.pkl`**, then evaluates the model and sends **DogStatsD** metrics to a **Datadog Agent** running on your machine.

## Project layout

| File | Purpose |
|------|---------|
| `train_model.py` | Load Iris, train/test split, train model, save `model.pkl` |
| `monitor.py` | Load model, predict, log to `predictions.log`, compute drift, send metrics |
| `model.pkl` | Created by training (not committed) |
| `predictions.log` | Append-only prediction log (created/updated by `monitor.py`) |
| `drift_plot.png` | Written by `monitor.py`: matplotlib view of KS p-values and drift score |
| `requirements.txt` | Python dependencies |

## Metrics

| Metric | Type | Meaning |
|--------|------|---------|
| `ml.model.accuracy` | gauge | Hold-out accuracy on the stratified Iris test split (same split as training, `random_state=42`). |
| `ml.data_drift.score` | gauge | `1 - mean(p_value)` across features from `scipy.stats.ks_2samp` comparing clean test features vs test features with Gaussian noise. Higher values suggest stronger separation between the two samples (useful as a demo drift signal). |

Metrics are emitted with **`statsd.gauge`** via the `datadog` library (DogStatsD → Agent).

The script also calls **`datadog.initialize`** with your **API key** and **App key** so the client is configured as requested; custom metrics still flow through **DogStatsD** to the Agent.

## Setup

### 1. Python environment

```bash
cd /path/to/exp_8
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Datadog Agent (localhost)

Metrics are received on **UDP port 8125** (DogStatsD). Install and start the Agent on the same host.

- **macOS (Homebrew)** — follow [Datadog macOS Agent install](https://docs.datadoghq.com/agent/basic_agent_usage/osx/?tab=agentv6v7):
  - Install the DMG or use the documented install command from Datadog.
  - Add your **API key** in the Agent configuration so the Agent can forward metrics to Datadog.
- **Docker (optional)** — run the Agent container with DogStatsD exposed, e.g. map port `8125/udp`.

Confirm the Agent is running and listening on `localhost:8125` before expecting metrics in the app.

### 3. Credentials

Set environment variables (recommended):

```bash
export DD_API_KEY="your_datadog_api_key"
export DD_APP_KEY="your_datadog_app_key"
```

If unset, `monitor.py` falls back to placeholders `YOUR_API_KEY` / `YOUR_APP_KEY` for initialization (replace in code or use env vars before production).

Optional DogStatsD overrides:

```bash
export DD_AGENT_HOST=localhost
export DD_DOGSTATSD_PORT=8125
```

## How to run

### Train and save the model

```bash
python train_model.py
```

This writes **`model.pkl`** next to the scripts.

### One-shot monitoring

```bash
python monitor.py
```

Prints **accuracy** and **drift score**, appends lines to **`predictions.log`**, sends **`ml.model.accuracy`** and **`ml.data_drift.score`** via StatsD, and opens a **matplotlib** window while saving **`drift_plot.png`** (per-feature KS p-values, mean line, and the aggregate drift score bar).

- Headless / CI: `python monitor.py --no-show` (still saves `drift_plot.png`).
- Skip plotting entirely: `python monitor.py --no-plot`.

### Real-time monitoring (bonus)

Re-runs evaluation every few seconds (new Gaussian noise each cycle for drift):

```bash
python monitor.py --watch --interval 5
```

Optional iteration cap:

```bash
python monitor.py --watch --interval 3 --max-iter 10
```

If **`model.pkl`** is missing, the script exits with an error and a clear message to run **`train_model.py`** first.

## Viewing data in Datadog

- **Metrics** — search for `ml.model.accuracy` and `ml.data_drift.score` in Metrics Explorer.
- **Logs** — open **`predictions.log`** locally for per-row prediction audit.

## Notes

- Train and monitor scripts share **`RANDOM_STATE = 42`** and the same split parameters so the hold-out set matches.
- Drift is **simulated** with `numpy` Gaussian noise; KS tests compare each feature’s marginal distribution before vs after noise.
