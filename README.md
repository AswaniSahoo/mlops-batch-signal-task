# ML/MLOps Batch Signal Task

This repository contains a minimal reproducible batch job for computing a binary trading-style signal from OHLCV data.

## Files

- `run.py`: command-line batch job.
- `config.yaml`: deterministic job config.
- `data.csv`: normalized OHLCV input data.
- `requirements.txt`: pinned Python dependencies.
- `Dockerfile`: one-command container run.
- `metrics.json`: sample successful metrics output after running locally.
- `run.log`: sample successful log output after running locally.

## Local Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the job:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Run

Build the image:

```bash
docker build -t mlops-task .
```

Run the container:

```bash
docker run --rm mlops-task
```

The container writes `metrics.json` and `run.log` inside `/app` and prints the final metrics JSON to stdout.

## Rolling Mean Policy

For the first `window - 1` rows, the rolling mean is computed using all available rows so far. This ensures every row receives a signal. The first row's rolling mean equals its close value, so its signal is `0`.

## Example Metrics

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4992,
  "latency_ms": 41,
  "seed": 42,
  "status": "success"
}
```
