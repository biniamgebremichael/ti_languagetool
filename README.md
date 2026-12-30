# `ti_languagetool` — Standalone Tigrinya Spell & Grammar Checker

Lightweight, Tigrinya-only LanguageTool-compatible HTTP server powered by FastAPI, PostgreSQL, and `ti_pyfoma`'s 1.55M-word minimized DFA.

## Features

* **Compiled DFA Spell Checker (`MORFOLOGIK_RULE_TI`)**: Uses `data/dfa.pkl.gz` (minimized DAFSA built from `ti_pyfoma` with 1,556,267 words, 100,862 states, 656,400 arcs) + Ge'ez-aware edit-distance suggestions and frequency ranking.
* **Tigrinya Rules (inspired by LanguageTool's `ar` and `ti` modules)**:
  * `TI_ARCHAIC_GEEZ`: Flags archaic `ኅ/ሠ/ፀ` characters and suggests modern `ሀ/ሰ/ጸ`.
  * `TI_PUNCTUATION_RULE` & `WHITESPACE_RULE` & `TI_UNPAIRED_BRACKETS`: Spacing around `።፣፤፥፦፧`, repeated punctuation, ASCII `,`/`;` in Ge'ez text, unpaired brackets/quotes.
  * `TI_WORD_BOUNDARY_SPLIT`: Detects wrongly merged `ስለ|ምስ|ከም|እንተ|ብዘይ` + word tokens.
  * `TI_SPELLING_COHERENCY`: Flags mixing variant spellings (e.g., `ኩሉ` vs `ኵሉ`) within one document.
  * `TI_WORD_REPEAT_RULE`, `TI_REDUNDANCY_REPLACE`, `TI_SIMPLE_REPLACE`: Repeated words (exempting Tigrinya reduplicatives like `ቀስ ቀስ`), redundancies, and common typos.
  * `TI_WRONG_WORD_IN_CONTEXT`: Minimal-pair context checks (e.g., `ሓደ/ሀደ`, `ዓይኒ/ኣይኒ`).
  * Declarative POS/pattern grammar rules (`data/grammar_rules.yaml`), backed by a multi-tag POS lexicon (`data/pos_lexicon.pkl.gz`) and rule-based disambiguator.
* **Database-backed Users & Personalized Dictionaries (MySQL / MariaDB / PostgreSQL / SQLite)**:
  * LanguageTool `/v2/check`, `/v2/check/html` (Grammarly-style formatted HTML checker), `/v2/words`, `/v2/words/add`, `/v2/words/delete`, `/v2/languages`, `/v2/info`, `/v2/rules`, `/v2/maxtextlength`.
  * Auth & shared dictionary groups `/v1/auth/register`, `/v1/auth/login`, `/v1/auth/me`, `/v1/auth/apikey/rotate`, `/v1/groups`.
  * Configured via LanguageTool-style `languagetool.config` (`maxTextLength`, `dbDriver`, `dbUrl`, `dbUsername`, `dbPassword`) or environment variables.
  * TinyMCE 5 + Grammarly-style rich-text editor frontend in `ui/` served at `/` (defaulting to `test@lomitec.com` / `R387PDHCFEMWJ0NY` until users sign in).

## Configuration (`languagetool.config`)

Edit `languagetool.config` using standard LanguageTool `.properties` keys (DB credentials live here, not in `docker-compose.yml`):

```properties
maxTextLength=20000
dbDriver=org.mariadb.jdbc.Driver
dbUrl=jdbc:mysql://localhost:3306/languagetool
dbUsername=languagetool
dbPassword=asda
```

* Because `api` uses `network_mode: host` in `docker-compose.yml`, `localhost:3306` connects directly to MySQL running on your Linux host (and `api` listens on port `8010`).
* Supported JDBC URLs: `jdbc:mysql://...`, `jdbc:mariadb://...`, `jdbc:postgresql://...`, `jdbc:sqlite:...`.

## Quick Start (Docker: `api` + `tiroberta-api`)

```bash
docker compose up --build -d
```

* `api` runs on `http://localhost:8010/` and mounts `./languagetool.config:/app/languagetool.config:ro`.
* `tiroberta-api` binds `127.0.0.1:8000` (`fgaim/tiroberta-base` contextual reranker). `api` calls `http://127.0.0.1:8000/rank-suggestions` and falls back to DFA/frequency ranking while the model warms up or if offline.

### Linux Without Docker Compose

```bash
docker network create ti_lt_network

docker build -t tiroberta-api ./tiroberta-api
docker run -d --name tiroberta-api --restart unless-stopped --network ti_lt_network \
  -v ti_lt_hf_cache:/data/hf_cache -p 8000:8000 tiroberta-api

docker build -t ti-languagetool .
docker run -d --name ti-languagetool --restart unless-stopped --network ti_lt_network \
  --add-host=host.docker.internal:host-gateway \
  -e TIROBERTA_API_URL=http://tiroberta-api:8000 \
  -v "$(pwd)/languagetool.config:/app/languagetool.config:ro" \
  -p 8010:8010 ti-languagetool
```

## Syncing Dictionary Updates from `ti_pyfoma`

```bash
python scripts/sync_dict.py --pyfoma-dir D:\projects\github\ti_pyfoma
```

## Local Development & Tests

```bash
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pytest -v
.\venv\Scripts\python.exe -m uvicorn ti_languagetool.api.main:app --reload --port 8010
```
