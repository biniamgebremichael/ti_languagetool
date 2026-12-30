# `tiroberta-api` — Contextual Spell-Check Reranker (`fgaim/tiroberta-base`)

Standalone FastAPI service running alongside `ti_languagetool` on the shared Docker network (`ti_lt_network`).

## Run with Docker Compose

From the parent `ti_languagetool` directory:

```bash
docker compose up --build -d
```

On first startup, the service downloads `fgaim/tiroberta-base` (~500 MB) into the persistent `ti_lt_hf_cache` volume so subsequent restarts and rebuilds are fast.

## Endpoints

* `GET /health` — Health check (`{"status": "ok", "model": "fgaim/tiroberta-base", "device": "cpu"}`)
* `POST /rank-suggestions` — Reranks spell-check candidates in sentence context using pseudo-log-likelihood minus weighted edit cost
* `POST /fill-mask` — Raw masked token prediction for debugging (`<mask>`)

### Example: `/rank-suggestions`

From inside the `ti_languagetool` container, call `http://tiroberta-api:8000/rank-suggestions` (or `http://localhost:8000/rank-suggestions` from the host):

```bash
curl -X POST http://localhost:8000/rank-suggestions \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {
        "left_context": "ሓደ ሰብኣይ",
        "right_context": "ይጋልብ ኣሎ።",
        "candidates": [
          {"word": "ፈረስ", "edit_cost": 1.0},
          {"word": "ፋራስ", "edit_cost": 1.0}
        ]
      }
    ]
  }'
```
