# Data Filter Engine

Massive-scale data processing pipeline with streaming ingestion, composable filters (rule-based, statistical, and ML-driven), and parallel chunk execution.

## Features

- **Streaming Ingestion**: Process CSV/Parquet files in configurable chunks without loading everything into memory.
- **Composable Filters**: Chain rule-based, statistical, and ML anomaly filters.
- **ML Data Quality**: Uses `IsolationForest` to auto-score and drop anomalous/bad records.
- **Parallel Execution**: Process chunks across CPU cores with `ProcessPoolExecutor`.
- **FastAPI Interface**: Submit filter jobs, track progress, and download results via HTTP.
- **Rich CLI**: Pretty-print progress and summaries in the terminal.

## Quick Start

```bash
cd data-filter-engine
make install

# Run the sample CLI pipeline
make run-sample

# Or start the API
make run-api
```

## Architecture

```
Ingest (chunks)
   |
   v
Filter Pipeline (parallel per chunk)
   |-- RuleFilter: column conditions, null checks, regex
   |-- StatsFilter: z-score, IQR outlier removal
   |-- MLFilter: IsolationForest anomaly scoring
   |
   v
Sink (Parquet / CSV)
```

## Filter Configuration

Filters are declared in YAML/JSON and validated via Pydantic:

```yaml
filters:
  - type: rule
    conditions:
      - column: age
        operator: ">="
        value: 0
      - column: email
        operator: regex
        value: ".+@.+\\..+"
  - type: stats
    columns: ["revenue", "clicks"]
    method: zscore
    threshold: 3.0
  - type: ml
    columns: ["revenue", "clicks", "latency_ms"]
    contamination: 0.05
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/jobs` | Submit a filter job |
| GET | `/jobs/{job_id}` | Get job status & metrics |
| GET | `/jobs/{job_id}/download` | Download filtered output |

## Tests

```bash
make test
```
