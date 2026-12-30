"""LanguageTool-compatible /v2/ HTTP endpoints."""

import json
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session

from ..config import settings
from ..db import repository
from ..db.database import get_db
from ..nlp.html_checker import extract_plain_from_html, render_annotated_html
from ..nlp.pipeline import TigrinyaPipeline
from ..nlp.tokenizer import split_sentences
from ..rules.base import build_context_snippet
from .auth import resolve_optional_user
from .schemas import (
    CategoryInfo,
    CheckResponse,
    ContextSnippet,
    DetectedLanguage,
    HtmlCheckResponse,
    LanguageInfo,
    MatchItem,
    Replacement,
    RuleInfo,
    SoftwareInfo,
    WordAddResponse,
    WordDeleteResponse,
    WordsResponse,
)

router = APIRouter(prefix="/v2", tags=["LanguageTool v2"])

_SUPPORTED_LANGS = {
    "ti": ("Tigrinya", "ti"),
    "ti-er": ("Tigrinya (Eritrea)", "ti-ER"),
    "ti-et": ("Tigrinya (Ethiopia)", "ti-ET"),
    "auto": ("Tigrinya", "ti"),
}


async def _extract_params(request: Request) -> Dict[str, Any]:
    """Read parameters uniformly from query string, form-urlencoded (UTF-8 or percent-encoded), multipart, or JSON."""
    params: Dict[str, Any] = dict(request.query_params)
    if request.method in ("POST", "PUT", "PATCH"):
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            body = await request.json()
            if isinstance(body, dict):
                params.update(body)
        elif "multipart/form-data" in ctype:
            form = await request.form()
            for k, v in form.items():
                params[k] = v
        else:
            raw_bytes = await request.body()
            if raw_bytes:
                try:
                    raw_text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    raw_text = raw_bytes.decode("latin-1")
                for k, v in parse_qsl(raw_text, keep_blank_values=True, encoding="utf-8"):
                    params[k] = v
    return params


def _split_csv(val: Optional[str]) -> List[str]:
    if not val:
        return []
    return [x.strip() for x in str(val).split(",") if x.strip()]


def _extract_text_from_data(raw_data: Any) -> str:
    data = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Invalid 'data' payload")
    if "text" in data and data["text"] is not None:
        return str(data["text"])
    if "annotation" in data and isinstance(data["annotation"], list):
        parts: List[str] = []
        for item in data["annotation"]:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "interpretAs" in item:
                    parts.append(str(item["interpretAs"]))
        return "".join(parts)
    raise HTTPException(status_code=400, detail="'data' JSON requires 'text' or 'annotation'")


def _find_sentence_text(sentences, offset: int, fallback: str) -> str:
    for s in sentences:
        if s.start <= offset < s.end:
            return s.text.strip()
    return fallback


@router.get("/languages")
def get_languages() -> List[dict]:
    return [
        {"name": "Tigrinya", "code": "ti", "longCode": "ti"},
        {"name": "Tigrinya (Eritrea)", "code": "ti", "longCode": "ti-ER"},
        {"name": "Tigrinya (Ethiopia)", "code": "ti", "longCode": "ti-ET"},
    ]


@router.get("/info")
def get_info(request: Request) -> dict:
    pipeline: TigrinyaPipeline = request.app.state.pipeline
    return {
        "software": {
            "name": settings.app_name,
            "version": settings.app_version,
            "apiVersion": 1,
            "premium": False,
        },
        "dictionary": pipeline.speller.meta,
        "rulesCount": len(pipeline.registry.rules),
    }


@router.get("/rules")
def get_rules(request: Request) -> dict:
    pipeline: TigrinyaPipeline = request.app.state.pipeline
    return {"rules": pipeline.registry.list_metadata()}


@router.get("/maxtextlength", response_class=PlainTextResponse)
def get_max_text_length() -> str:
    return str(settings.max_text_length)


def _serialize_matches(text: str, raw_matches) -> List[MatchItem]:
    sentences = split_sentences(text)
    items: List[MatchItem] = []
    for m in raw_matches:
        snippet, rel_off, rel_len = build_context_snippet(text, m.offset, m.length)
        sent_text = _find_sentence_text(sentences, m.offset, snippet)
        type_name = "UnknownWord" if m.rule_id == "MORFOLOGIK_RULE_TI" else "Other"
        items.append(
            MatchItem(
                message=m.message,
                shortMessage=m.short_message,
                replacements=[Replacement(value=r) for r in m.replacements],
                offset=m.offset,
                length=m.length,
                context=ContextSnippet(text=snippet, offset=rel_off, length=rel_len),
                sentence=sent_text,
                type={"typeName": type_name},
                rule=RuleInfo(
                    id=m.rule_id,
                    subId=m.sub_id,
                    description=m.rule_description,
                    issueType=m.issue_type,
                    category=CategoryInfo(id=m.category_id, name=m.category_name),
                ),
            )
        )
    return items


def _run_pipeline_check(request: Request, params: Dict[str, Any], text: str, db: Session):
    if len(text) > settings.max_text_length:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Text exceeds max length of {settings.max_text_length} characters",
        )

    lang_raw = str(params.get("language") or "ti").strip().lower()
    if lang_raw not in _SUPPORTED_LANGS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{params.get('language')}'. Supported: ti, ti-ER, ti-ET, auto",
        )
    lang_name, lang_code = _SUPPORTED_LANGS[lang_raw]

    user = resolve_optional_user(
        request,
        db,
        username=params.get("username"),
        api_key=params.get("apiKey"),
    )
    dict_names = _split_csv(params.get("dicts"))
    ignore_words = repository.get_all_ignore_words_set(
        db, user.id if user else None, dict_names=dict_names
    )

    enabled_only = str(params.get("enabledOnly", "false")).lower() in ("true", "1")
    raw_ctx = params.get("useContext")
    if raw_ctx is None:
        raw_ctx = params.get("contextAware")
    use_context = False if raw_ctx is None else str(raw_ctx).lower() in ("true", "1", "yes", "on")
    pipeline: TigrinyaPipeline = request.app.state.pipeline

    raw_matches = pipeline.check(
        text,
        ignore_words=ignore_words,
        max_suggestions=settings.default_max_suggestions,
        use_context=use_context,
        enabled_rules=_split_csv(params.get("enabledRules")),
        disabled_rules=_split_csv(params.get("disabledRules")),
        enabled_categories=_split_csv(params.get("enabledCategories")),
        disabled_categories=_split_csv(params.get("disabledCategories")),
        enabled_only=enabled_only,
    )
    return lang_name, lang_code, raw_matches, pipeline.last_context_rerank_used


@router.post("/check", response_model=CheckResponse)
async def check_text(request: Request, db: Session = Depends(get_db)) -> CheckResponse:
    params = await _extract_params(request)

    has_text = params.get("text") is not None
    has_data = params.get("data") is not None
    if has_text and has_data:
        raise HTTPException(status_code=400, detail="Set only 'text' or 'data', not both")
    if not has_text and not has_data:
        raise HTTPException(status_code=400, detail="Missing 'text' or 'data' parameter")

    text = str(params["text"]) if has_text else _extract_text_from_data(params["data"])
    lang_name, lang_code, raw_matches, context_used = await run_in_threadpool(
        _run_pipeline_check, request, params, text, db
    )

    return CheckResponse(
        software=SoftwareInfo(name=settings.app_name, version=settings.app_version),
        language=LanguageInfo(
            name=lang_name,
            code=lang_code,
            detectedLanguage=DetectedLanguage(name=lang_name, code=lang_code, confidence=1.0),
        ),
        matches=await run_in_threadpool(_serialize_matches, text, raw_matches),
        contextAware=context_used,
    )


@router.post("/check/html", response_model=HtmlCheckResponse)
async def check_html(request: Request, db: Session = Depends(get_db)) -> HtmlCheckResponse:
    """Grammarly-style HTML document checker: preserves formatting tags and maps rule matches back to spans."""
    params = await _extract_params(request)
    raw_html = params.get("html")
    if raw_html is None:
        raise HTTPException(status_code=400, detail="Missing 'html' parameter")

    plain_text, nodes = extract_plain_from_html(str(raw_html))
    lang_name, lang_code, raw_matches, context_used = await run_in_threadpool(
        _run_pipeline_check, request, params, plain_text, db
    )

    annotate = str(params.get("annotate", "true")).lower() in ("true", "1")
    words_map: Dict[str, List[str]] = {}
    for m in raw_matches:
        if m.replacements:
            span = plain_text[m.offset : m.offset + m.length]
            if span not in words_map:
                words_map[span] = list(m.replacements)

    annotated_html = render_annotated_html(nodes, raw_matches) if annotate else None

    return HtmlCheckResponse(
        software=SoftwareInfo(name=settings.app_name, version=settings.app_version),
        language=LanguageInfo(
            name=lang_name,
            code=lang_code,
            detectedLanguage=DetectedLanguage(name=lang_name, code=lang_code, confidence=1.0),
        ),
        matches=_serialize_matches(plain_text, raw_matches),
        contextAware=context_used,
        plainText=plain_text,
        annotatedHtml=annotated_html,
        words=words_map,
    )


@router.get("/words", response_model=WordsResponse)
def list_words(
    request: Request,
    username: Optional[str] = Query(default=None),
    apiKey: Optional[str] = Query(default=None),
    dicts: Optional[str] = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=10, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> WordsResponse:
    user = resolve_optional_user(request, db, username=username, api_key=apiKey)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required (username/apiKey or Bearer token)")
    words = repository.get_words(db, user.id, dict_names=_split_csv(dicts), offset=offset, limit=limit)
    return WordsResponse(words=words)


@router.post("/words/add", response_model=WordAddResponse)
async def add_word_endpoint(request: Request, db: Session = Depends(get_db)) -> WordAddResponse:
    params = await _extract_params(request)
    user = resolve_optional_user(request, db, username=params.get("username"), api_key=params.get("apiKey"))
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required (username/apiKey or Bearer token)")

    group_name = params.get("dict")
    try:
        if params.get("mode") == "batch":
            words_raw = str(params.get("words") or "").split()
            added_cnt = repository.add_words_batch(db, user.id, words_raw, group_name=group_name)
            return WordAddResponse(added=added_cnt > 0)
        word = params.get("word")
        if not word:
            raise HTTPException(status_code=400, detail="'word' parameter missing")
        added = repository.add_word(db, user.id, str(word), group_name=group_name)
        return WordAddResponse(added=added)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/words/delete", response_model=WordDeleteResponse)
async def delete_word_endpoint(request: Request, db: Session = Depends(get_db)) -> WordDeleteResponse:
    params = await _extract_params(request)
    user = resolve_optional_user(request, db, username=params.get("username"), api_key=params.get("apiKey"))
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required (username/apiKey or Bearer token)")

    group_name = params.get("dict")
    try:
        if params.get("mode") == "batch":
            words_raw = str(params.get("words") or "").split()
            deleted = repository.delete_words_batch(db, user.id, words_raw, group_name=group_name)
            return WordDeleteResponse(deleted=deleted)
        word = params.get("word")
        if not word:
            raise HTTPException(status_code=400, detail="'word' parameter missing")
        deleted = repository.delete_word(db, user.id, str(word), group_name=group_name)
        return WordDeleteResponse(deleted=deleted)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
