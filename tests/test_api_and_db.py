"""Integration tests for FastAPI LanguageTool v2 endpoints, auth, guest, email verification, and Firestore."""

from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from ti_languagetool.api.main import create_app
from ti_languagetool.config import Settings, jdbc_to_sqlalchemy_url, settings
from ti_languagetool.nlp.pipeline import TigrinyaPipeline
from ti_languagetool.nlp.speller import TigrinyaDFASpeller
from ti_languagetool.nlp.tagger import TigrinyaTagger


class _FakeSnap:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]]) -> None:
        self.id = doc_id
        self._data = dict(data) if data is not None else None
        self.exists = data is not None

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return dict(self._data) if self._data is not None else None


class _FakeDocRef:
    def __init__(self, col: "_FakeCollection", doc_id: str) -> None:
        self._col = col
        self.id = doc_id

    def get(self) -> _FakeSnap:
        return _FakeSnap(self.id, self._col._docs.get(self.id))

    def set(self, data: Dict[str, Any], merge: bool = False) -> None:
        if merge and self.id in self._col._docs:
            merged = dict(self._col._docs[self.id])
            merged.update(data)
            self._col._docs[self.id] = merged
        else:
            self._col._docs[self.id] = dict(data)


class _FakeQuery:
    def __init__(self, col: "_FakeCollection", filters=None, max_results=None) -> None:
        self._col = col
        self._filters = list(filters or [])
        self._limit = max_results

    def where(self, field: str, op: str, value: Any) -> "_FakeQuery":
        return _FakeQuery(self._col, self._filters + [(field, op, value)], self._limit)

    def limit(self, count: int) -> "_FakeQuery":
        return _FakeQuery(self._col, self._filters, count)

    def stream(self):
        out = []
        for doc_id, data in self._col._docs.items():
            matched = True
            for field, op, val in self._filters:
                cur = data.get(field)
                if op == "==" and cur != val:
                    matched = False
                    break
                if op == "array_contains" and (not isinstance(cur, list) or val not in cur):
                    matched = False
                    break
            if matched:
                out.append(_FakeSnap(doc_id, data))
                if self._limit is not None and len(out) >= self._limit:
                    break
        return out


class _FakeCollection:
    def __init__(self) -> None:
        self._docs: Dict[str, Dict[str, Any]] = {}

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self, doc_id)

    def where(self, field: str, op: str, value: Any) -> _FakeQuery:
        return _FakeQuery(self, [(field, op, value)])


class FakeFirestoreClient:
    """Lightweight in-memory Firestore double for unit tests."""

    def __init__(self) -> None:
        self._collections: Dict[str, _FakeCollection] = {}

    def collection(self, name: str) -> _FakeCollection:
        return self._collections.setdefault(name, _FakeCollection())


def _build_test_pipeline() -> TigrinyaPipeline:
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
    return TigrinyaPipeline(settings.data_dir, speller=speller, tagger=tagger)


def _extract_token(verify_url: str) -> str:
    return parse_qs(urlparse(verify_url).query)["token"][0]


def _register_and_verify(client: TestClient, sent_emails: List[dict], email: str, password: str) -> dict:
    reg = client.post("/v1/auth/register", json={"email": email, "password": password})
    assert reg.status_code == 201
    body = reg.json()
    assert body["verification_required"] is True
    assert body["email_sent"] is True
    token = _extract_token(sent_emails[-1]["url"])

    # Unverified login must be rejected
    pre = client.post("/v1/auth/login", json={"email": email, "password": password})
    assert pre.status_code == 403

    ver = client.post("/v1/auth/verify-email", json={"token": token})
    assert ver.status_code == 200
    return ver.json()


@pytest.fixture()
def sent_emails() -> List[dict]:
    return []


@pytest.fixture()
def client(tmp_path: Path, sent_emails: List[dict]):
    db_path = tmp_path / "test_ti_lt.db"

    def _capture_email(to_email: str, verify_url: str, subject: str) -> bool:
        sent_emails.append({"to": to_email, "url": verify_url, "subject": subject})
        return True

    app = create_app(
        database_url=f"sqlite:///{db_path.as_posix()}",
        pipeline=_build_test_pipeline(),
        email_sender=_capture_email,
    )
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def firestore_client_app(sent_emails: List[dict]):
    fake_fs = FakeFirestoreClient()

    def _capture_email(to_email: str, verify_url: str, subject: str) -> bool:
        sent_emails.append({"to": to_email, "url": verify_url, "subject": subject})
        return True

    app = create_app(
        firestore_client=fake_fs,
        pipeline=_build_test_pipeline(),
        email_sender=_capture_email,
    )
    with TestClient(app) as tc:
        yield tc, fake_fs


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


def test_auth_personal_dictionary_and_v2_check(client: TestClient, sent_emails: List[dict]):
    # 1. Register + verify email
    creds = _register_and_verify(client, sent_emails, "biniam@example.com", "secret123")
    api_key = creds["api_key"]
    token = creds["access_token"]
    assert len(api_key) == 16

    # Login now succeeds
    login_res = client.post("/v1/auth/login", json={"email": "biniam@example.com", "password": "secret123"})
    assert login_res.status_code == 200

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


def test_group_dictionary_sharing_and_batch_words(client: TestClient, sent_emails: List[dict]):
    u1 = _register_and_verify(client, sent_emails, "owner@example.com", "password1")
    u2 = _register_and_verify(client, sent_emails, "member@example.com", "password2")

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


def test_html_check_endpoint_and_ui_routes(client: TestClient, sent_emails: List[dict]):
    # Register + verify user and add custom ignored word
    reg = _register_and_verify(client, sent_emails, "htmluser@example.com", "password123")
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

    # UI routes served cleanly: context-aware OFF by default, busy overlay, auto-check, no hardcoded @lomitec email
    ui_html = client.get("/")
    assert ui_html.status_code == 200
    assert "test@lomitec.com" not in ui_html.text
    assert "guest@lomitec.com" not in ui_html.text
    assert 'id="contextCheckToggle" type="checkbox" />' in ui_html.text
    assert "Context AI: Off" in ui_html.text
    assert 'id="autoCheckToggle" type="checkbox" checked' in ui_html.text
    assert 'id="editorBusyOverlay"' in ui_html.text
    assert client.get("/ui/config.js").status_code == 200
    assert client.get("/config.js").status_code == 200
    assert client.get("/styles.css").status_code == 200
    app_js = client.get("/app.js")
    assert app_js.status_code == 200
    assert "ensureGuestSession" in app_js.text
    assert "test@lomitec.com" not in app_js.text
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


def test_passwordless_guest_get_verify_and_migration(client: TestClient, sent_emails: List[dict]):
    # Guest account requires no password and does not use guest@lomitec.com
    g = client.post("/v1/auth/guest")
    assert g.status_code == 201
    g_data = g.json()
    assert g_data["is_guest"] is True
    assert g_data["email"] is None
    assert "lomitec.com" not in (g_data.get("username") or "")

    # Guest adds word using apiKey alone (no username/email)
    add_g = client.post("/v2/words/add", data={"apiKey": g_data["api_key"], "word": "ገብረረ"})
    assert add_g.status_code == 200
    assert add_g.json()["added"] is True

    chk_g = client.post("/v2/check", data={"language": "ti", "apiKey": g_data["api_key"], "text": "ገብረረ ኣስመራ።"})
    assert chk_g.status_code == 200
    assert chk_g.json()["matches"] == []

    # Guest cannot log in with password endpoint
    bad_login = client.post("/v1/auth/login", json={"email": "", "password": ""})
    assert bad_login.status_code == 401

    # Register new user -> resend verification -> verify via POST with X-Guest-Token merges words
    reg = client.post("/v1/auth/register", json={"email": "newuser@example.com", "password": "secret123"})
    assert reg.status_code == 201
    first_token = _extract_token(sent_emails[-1]["url"])

    resend = client.post("/v1/auth/resend-verification", json={"email": "newuser@example.com"})
    assert resend.status_code == 200
    assert resend.json()["email_sent"] is True
    second_token = _extract_token(sent_emails[-1]["url"])
    assert second_token != first_token

    ver = client.post(
        "/v1/auth/verify-email",
        headers={"X-Guest-Token": g_data["access_token"]},
        json={"token": second_token},
    )
    assert ver.status_code == 200
    u_data = ver.json()
    assert u_data["email"] == "newuser@example.com"
    assert u_data["email_verified"] is True

    # Guest word migrated into new account
    words = client.get("/v2/words", headers={"Authorization": f"Bearer {u_data['access_token']}"})
    assert words.status_code == 200
    assert words.json()["words"] == ["ገብረረ"]

    # Also test GET /v1/auth/verify-email HTML page
    reg2 = client.post("/v1/auth/register", json={"email": "htmlverify@example.com", "password": "secret123"})
    assert reg2.status_code == 201
    t2 = _extract_token(sent_emails[-1]["url"])
    html_ver = client.get(f"/v1/auth/verify-email?token={t2}")
    assert html_ver.status_code == 200
    assert "Email Verified" in html_ver.text


def test_firestore_backend_and_json_ignored_words_document(firestore_client_app, sent_emails: List[dict]):
    tc, fake_fs = firestore_client_app
    health = tc.get("/health")
    assert health.status_code == 200
    assert health.json()["db_backend"] == "firestore"

    # Passwordless guest stored in Firestore users/ and ignored_words/ JSON doc
    guest = tc.post("/v1/auth/guest").json()
    assert guest["is_guest"] is True
    assert guest["email"] is None

    assert tc.post(
        "/v2/words/add",
        headers={"Authorization": f"Bearer {guest['access_token']}"},
        data={"word": "ገብረረ"},
    ).json()["added"] is True
    assert tc.post(
        "/v2/words/add",
        headers={"Authorization": f"Bearer {guest['access_token']}"},
        data={"word": "ተስፋይ"},
    ).json()["added"] is True

    me_g = tc.get("/v1/auth/me", headers={"Authorization": f"Bearer {guest['access_token']}"}).json()
    guest_id = str(me_g["id"])

    # Verify ignored_words uses ONE JSON array document per user (not 1 doc per word)
    iw_snap = fake_fs.collection("ignored_words").document(guest_id).get()
    assert iw_snap.exists
    iw_doc = iw_snap.to_dict()
    assert iw_doc["words"] == ["ገብረረ", "ተስፋይ"]

    # Verified account + group sharing in Firestore
    owner = _register_and_verify(tc, sent_emails, "fsowner@example.com", "pass1234")
    member = _register_and_verify(tc, sent_emails, "fsmember@example.com", "pass1234")

    assert tc.post(
        "/v1/groups",
        headers={"Authorization": f"Bearer {owner['access_token']}"},
        json={"name": "ti_news"},
    ).status_code == 201
    assert tc.post(
        "/v1/groups/ti_news/members",
        headers={"Authorization": f"Bearer {owner['access_token']}"},
        json={"email": "fsmember@example.com"},
    ).status_code == 200
    assert tc.post(
        "/v2/words/add",
        data={
            "username": "fsowner@example.com",
            "apiKey": owner["api_key"],
            "dict": "ti_news",
            "mode": "batch",
            "words": "ቫይረስ ባክተርያ",
        },
    ).json()["added"] is True

    chk = tc.post(
        "/v2/check",
        data={
            "language": "ti",
            "username": "fsmember@example.com",
            "apiKey": member["api_key"],
            "dicts": "ti_news",
            "text": "ቫይረስ ኣስመራ።",
        },
    )
    assert chk.status_code == 200
    assert chk.json()["matches"] == []

    # Delete a word and confirm cache is invalidated cleanly
    assert tc.post(
        "/v2/words/delete",
        headers={"Authorization": f"Bearer {guest['access_token']}"},
        data={"word": "ገብረረ"},
    ).json()["deleted"] is True
    chk_after_del = tc.post(
        "/v2/check",
        headers={"Authorization": f"Bearer {guest['access_token']}"},
        data={"language": "ti", "text": "ገብረረ ኣስመራ።"},
    )
    assert "MORFOLOGIK_RULE_TI" in [m["rule"]["id"] for m in chk_after_del.json()["matches"]]

