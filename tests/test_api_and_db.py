"""Integration tests for FastAPI LanguageTool v2 endpoints, auth, and DB dictionaries."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ti_languagetool.api.main import create_app
from ti_languagetool.config import Settings, jdbc_to_sqlalchemy_url, settings
from ti_languagetool.nlp.pipeline import TigrinyaPipeline
from ti_languagetool.nlp.speller import TigrinyaDFASpeller
from ti_languagetool.nlp.tagger import TigrinyaTagger


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "test_ti_lt.db"
    speller = TigrinyaDFASpeller.from_words(
        ["ገበረ", "ሰርሐ", "ኣስመራ", "ንሶም", "ተመሃሮ", "እዮም", "እዩ", "ንሳ", "መምህር", "እያ"],
        freqs={"ገበረ": 5000, "ሰርሐ": 3000},
    )
    tagger = TigrinyaTagger.from_dict(
        {
            "ገበረ": [("ገበረ", "VB")],
            "ክእለት": [("ክእለት", "NN")],
            "ጸሓፋይ": [("ጸሓፋይ", "NN")],
        }
    )
    pipeline = TigrinyaPipeline(settings.data_dir, speller=speller, tagger=tagger)
    app = create_app(database_url=f"sqlite:///{db_path.as_posix()}", pipeline=pipeline)
    with TestClient(app) as tc:
        yield tc


def test_info_languages_and_health(client: TestClient):
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    langs = client.get("/v2/languages")
    assert langs.status_code == 200
    codes = {x["longCode"] for x in langs.json()}
    assert {"ti", "ti-ER", "ti-ET"}.issubset(codes)

    rules = client.get("/v2/rules")
    assert rules.status_code == 200
    assert len(rules.json()["rules"]) >= 10


def test_auth_personal_dictionary_and_v2_check(client: TestClient):
    # 1. Register user
    reg = client.post("/v1/auth/register", json={"email": "biniam@example.com", "password": "secret123"})
    assert reg.status_code == 201
    creds = reg.json()
    api_key = creds["api_key"]
    token = creds["access_token"]
    assert len(api_key) == 16

    # 2. Check custom unknown word before adding -> flagged by MORFOLOGIK_RULE_TI
    res1 = client.post("/v2/check", data={"text": "ገብረረ ኣስመራ።", "language": "ti"})
    assert res1.status_code == 200
    m_ids1 = [m["rule"]["id"] for m in res1.json()["matches"]]
    assert "MORFOLOGIK_RULE_TI" in m_ids1

    # 3. Add word using LT username + apiKey form parameters
    add_res = client.post(
        "/v2/words/add",
        data={"username": "biniam@example.com", "apiKey": api_key, "word": "ገብረረ"},
    )
    assert add_res.status_code == 200
    assert add_res.json()["added"] is True

    # 4. List words via GET /v2/words
    words_res = client.get("/v2/words", params={"username": "biniam@example.com", "apiKey": api_key})
    assert words_res.status_code == 200
    assert words_res.json()["words"] == ["ገብረረ"]

    # 5. Check again with user credentials -> custom word is now accepted!
    res2 = client.post(
        "/v2/check",
        data={"text": "ገብረረ ኣስመራ።", "language": "ti", "username": "biniam@example.com", "apiKey": api_key},
    )
    assert res2.status_code == 200
    m_ids2 = [m["rule"]["id"] for m in res2.json()["matches"]]
    assert "MORFOLOGIK_RULE_TI" not in m_ids2

    # 6. Delete word and verify it is flagged again
    del_res = client.post(
        "/v2/words/delete",
        data={"username": "biniam@example.com", "apiKey": api_key, "word": "ገብረረ"},
    )
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    res3 = client.post(
        "/v2/check",
        headers={"Authorization": f"Bearer {token}"},
        json={"text": "ገብረረ ኣስመራ።", "language": "ti"},
    )
    assert "MORFOLOGIK_RULE_TI" in [m["rule"]["id"] for m in res3.json()["matches"]]


def test_group_dictionary_sharing_and_batch_words(client: TestClient):
    u1 = client.post("/v1/auth/register", json={"email": "owner@example.com", "password": "password1"}).json()
    u2 = client.post("/v1/auth/register", json={"email": "member@example.com", "password": "password2"}).json()

    # Owner creates group and shares with member
    g = client.post(
        "/v1/groups",
        headers={"Authorization": f"Bearer {u1['access_token']}"},
        json={"name": "medical_ti"},
    )
    assert g.status_code == 201

    add_m = client.post(
        "/v1/groups/medical_ti/members",
        headers={"Authorization": f"Bearer {u1['access_token']}"},
        json={"email": "member@example.com"},
    )
    assert add_m.status_code == 200

    # Owner batch-adds terms to group dictionary
    batch = client.post(
        "/v2/words/add",
        data={
            "username": "owner@example.com",
            "apiKey": u1["api_key"],
            "dict": "medical_ti",
            "mode": "batch",
            "words": "ቫይረስ ባክተርያ",
        },
    )
    assert batch.status_code == 200
    assert batch.json()["added"] is True

    # Member checks text with dicts=medical_ti -> shared terms are ignored
    chk = client.post(
        "/v2/check",
        data={
            "text": "ቫይረስ ኣስመራ።",
            "language": "ti",
            "username": "member@example.com",
            "apiKey": u2["api_key"],
            "dicts": "medical_ti",
        },
    )
    assert chk.status_code == 200
    assert [m["rule"]["id"] for m in chk.json()["matches"]] == []


def test_languagetool_config_mysql_jdbc_parsing(tmp_path: Path):
    cfg = tmp_path / "languagetool.config"
    cfg.write_text(
        "\n".join(
            [
                "maxTextLength=20000",
                "dbDriver=org.mariadb.jdbc.Driver",
                "dbPassword=asda",
                "dbUrl=jdbc:mysql://localhost:3306/languagetool",
                "dbUsername=languagetool",
            ]
        ),
        encoding="utf-8",
    )
    s = Settings().apply_lt_config(cfg)
    assert s.max_text_length == 20000
    assert s.database_url == "mysql+pymysql://languagetool:asda@localhost:3306/languagetool?charset=utf8mb4"

    # Also verify PostgreSQL JDBC translation
    assert (
        jdbc_to_sqlalchemy_url("jdbc:postgresql://db:5432/ti_lt", "u", "p@ss")
        == "postgresql+psycopg://u:p%40ss@db:5432/ti_lt"
    )


def test_raw_utf8_curl_form_urlencoded(client: TestClient):
    # Simulates: curl -X POST /v2/check -d "language=ti" -d "text=ንሶም ተመሃሮ እዩ ። ገብረረ ሠርሐ"
    raw_body = "language=ti&text=ንሶም ተመሃሮ እዩ ። ገብረረ ሠርሐ".encode("utf-8")
    res = client.post(
        "/v2/check",
        content=raw_body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert res.status_code == 200
    ids = [m["rule"]["id"] for m in res.json()["matches"]]
    assert "TI_COPULA_PLURAL_MISMATCH_EYU" in ids
    assert "TI_PUNCTUATION_RULE" in ids
    assert "MORFOLOGIK_RULE_TI" in ids
    assert "TI_ARCHAIC_GEEZ" in ids


def test_legacy_java_lt_schema_compatibility(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "legacy_lt.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email VARCHAR(191) NOT NULL,
            password VARCHAR(191) NOT NULL,
            api_key VARCHAR(16) DEFAULT NULL
        );
        CREATE TABLE ignore_words (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            ignore_word VARCHAR(191) NOT NULL,
            created_at TIMESTAMP NOT NULL,
            updated_at TIMESTAMP NOT NULL
        );
        INSERT INTO users (id, email, password, api_key)
        VALUES (1, 'test@lomitec.com', 'pwd', 'R387PDHCFEMWJ0NY');
        INSERT INTO ignore_words (user_id, ignore_word, created_at, updated_at)
        VALUES (1, 'ገብረረ', '2025-01-01 00:00:00', '2025-01-01 00:00:00');
        """
    )
    conn.commit()
    conn.close()

    speller = TigrinyaDFASpeller.from_words(["ገበረ", "ኣስመራ"])
    tagger = TigrinyaTagger.from_dict({})
    pipeline = TigrinyaPipeline(settings.data_dir, speller=speller, tagger=tagger)
    app = create_app(database_url=f"sqlite:///{db_path.as_posix()}", pipeline=pipeline)

    with TestClient(app) as tc:
        # ገብረረ is already in legacy ignore_words -> should NOT be flagged
        chk = tc.post(
            "/v2/check",
            data={
                "language": "ti",
                "username": "test@lomitec.com",
                "apiKey": "R387PDHCFEMWJ0NY",
                "text": "ገብረረ ኣስመራ።",
            },
        )
        assert chk.status_code == 200
        assert chk.json()["matches"] == []

        # Listing and adding words against legacy schema works cleanly
        words = tc.get("/v2/words", params={"username": "test@lomitec.com", "apiKey": "R387PDHCFEMWJ0NY"})
        assert words.status_code == 200
        assert words.json()["words"] == ["ገብረረ"]

        add_res = tc.post(
            "/v2/words/add",
            data={"username": "test@lomitec.com", "apiKey": "R387PDHCFEMWJ0NY", "word": "ተስፋይ"},
        )
        assert add_res.status_code == 200
        assert add_res.json()["added"] is True


def test_html_check_endpoint_and_ui_routes(client: TestClient):
    # Register user and add custom ignored word
    reg = client.post("/v1/auth/register", json={"email": "htmluser@example.com", "password": "password123"}).json()
    client.post(
        "/v2/words/add",
        json={"username": "htmluser@example.com", "apiKey": reg["api_key"], "word": "ተስፋምሕረት"},
    )

    sample_html = (
        '<h3>ኣስመራ</h3><p onclick="evil()">ንሶም ተመሃሮ <b>እዩ</b> ። ገብረረ ተስፋምሕረት '
        '<script>alert(1)</script><i>ሠርሐ</i></p>'
    )
    res = client.post(
        "/v2/check/html",
        json={
            "html": sample_html,
            "language": "ti",
            "username": "htmluser@example.com",
            "apiKey": reg["api_key"],
            "annotate": True,
        },
    )
    assert res.status_code == 200
    body = res.json()

    assert "<script>" not in body["annotatedHtml"]
    assert "onclick" not in body["annotatedHtml"]
    assert "<h3>ኣስመራ</h3>" in body["annotatedHtml"]
    assert "<b>" in body["annotatedHtml"]
    assert "<i>" in body["annotatedHtml"]
    assert "ti-lt-mark" in body["annotatedHtml"]

    ids = [m["rule"]["id"] for m in body["matches"]]
    assert "TI_COPULA_PLURAL_MISMATCH_EYU" in ids
    assert "TI_PUNCTUATION_RULE" in ids
    assert "MORFOLOGIK_RULE_TI" in ids
    assert "TI_ARCHAIC_GEEZ" in ids
    # Ignored word must not be flagged
    assert "ተስፋምሕረት" not in body["words"]
    assert "ገብረረ" in body["words"]

    # UI routes served cleanly: context-aware OFF by default, busy overlay & auto-check controls present
    ui_html = client.get("/")
    assert ui_html.status_code == 200
    assert 'id="contextCheckToggle" type="checkbox" />' in ui_html.text
    assert "Context AI: Off" in ui_html.text
    assert 'id="autoCheckToggle" type="checkbox" checked' in ui_html.text
    assert 'id="editorBusyOverlay"' in ui_html.text
    assert client.get("/ui/config.js").status_code == 200
    app_js = client.get("/ui/app.js")
    assert app_js.status_code == 200
    assert "initAutoCheckToggle" in app_js.text
    assert "setBusy(" in app_js.text
    styles_css = client.get("/ui/styles.css")
    assert styles_css.status_code == 200
    assert ".busy-overlay" in styles_css.text

    # Omitting useContext defaults to False (acts as if TiRoBERTa does not exist)
    res_default_ctx = client.post(
        "/v2/check/html",
        json={"html": "<p>ገብረረ</p>", "language": "ti"},
    )
    assert res_default_ctx.status_code == 200
    assert res_default_ctx.json()["contextAware"] is False

    res_v2_default = client.post("/v2/check", data={"language": "ti", "text": "ገብረረ"})
    assert res_v2_default.status_code == 200
    assert res_v2_default.json()["contextAware"] is False

