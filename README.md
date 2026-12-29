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

Edit `languagetool.config` using standard LanguageTool `.properties` keys:

```properties
maxTextLength=20000
dbDriver=org.mariadb.jdbc.Driver
dbUrl=jdbc:mysql://localhost:3306/languagetool
dbUsername=languagetool
dbPassword=asda
```

* When using `docker compose up --build`, `docker-compose.yml` starts MySQL and mounts `./languagetool.config` at `/app/languagetool.config` (set `dbUrl=jdbc:mysql://mysql:3306/languagetool` for the bundled container, or `jdbc:mysql://host.docker.internal:3306/languagetool` to connect to an external MySQL on your host).
* Supported JDBC URLs: `jdbc:mysql://...`, `jdbc:mariadb://...`, `jdbc:postgresql://...`, `jdbc:sqlite:...`.

## Quick Start (Docker)

```bash
docker compose up --build
```

Then open `http://localhost:8010/` (or Swagger docs at `http://localhost:8010/docs`).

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
