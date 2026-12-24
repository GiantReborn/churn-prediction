# API deployment

The FastAPI service is implemented in `src/api.py`.

Start locally using the promoted champion:

```bash
make compare-models
make api
```

Open the interactive API documentation at `http://127.0.0.1:8000/docs`.

Important endpoints:

```text
GET  /health
GET  /ready
GET  /model-info
POST /predict
POST /predict/batch
```

Run the service in Docker:

```bash
make docker-up
```

The model directory is mounted read-only into the container. The API loads the preprocessor and champion model once when the service starts.

Prediction observations are appended to `reports/predictions.jsonl`. Review a local summary with:

```bash
make monitor
```
