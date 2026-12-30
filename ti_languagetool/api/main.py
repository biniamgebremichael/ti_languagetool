"""FastAPI application entrypoint for Tigrinya LanguageTool."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..config import PROJECT_ROOT, settings
from ..db.database import configure_database, configure_firestore, init_db
from ..db.firestore_store import FirestoreStore
from ..nlp.pipeline import TigrinyaPipeline
from .mailer import EmailSenderFn
from .routes_v1 import router as v1_router
from .routes_v2 import router as v2_router

STATIC_DIR = Path(__file__).resolve().parent / "static"
UI_DIR = PROJECT_ROOT / "ui"


def create_app(
    *,
    database_url: Optional[str] = None,
    pipeline: Optional[TigrinyaPipeline] = None,
    firestore_client: Optional[object] = None,
    email_sender: Optional[EmailSenderFn] = None,
) -> FastAPI:
    db_url = database_url or settings.database_url
    use_firestore = firestore_client is not None or settings.resolve_db_backend(database_url) == "firestore"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.email_sender = email_sender
        if use_firestore:
            fs_store = FirestoreStore(
                client=firestore_client,
                project_id=settings.firestore_project_id,
                database=settings.firestore_database,
                words_cache_ttl_sec=settings.firestore_words_cache_ttl_sec,
            )
            app.state.firestore_store = fs_store
            configure_firestore(fs_store)
        else:
            app.state.firestore_store = None
            configure_database(db_url)
            init_db(db_url)
        if pipeline is not None:
            app.state.pipeline = pipeline
        else:
            p = TigrinyaPipeline(settings.data_dir)
            p.warmup()
            app.state.pipeline = p
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    origins = [o.strip() for o in settings.cors_allow_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(v2_router)
    app.include_router(v1_router)

    if UI_DIR.exists():
        app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")

        @app.get("/styles.css", include_in_schema=False)
        def ui_styles():
            return FileResponse(UI_DIR / "styles.css")

        @app.get("/config.js", include_in_schema=False)
        def ui_config():
            return FileResponse(UI_DIR / "config.js")

        @app.get("/app.js", include_in_schema=False)
        def ui_app():
            return FileResponse(UI_DIR / "app.js")

    @app.get("/health")
    def health() -> dict:
        p: TigrinyaPipeline = app.state.pipeline
        return {
            "status": "ok",
            "db_backend": "firestore" if getattr(app.state, "firestore_store", None) is not None else "sqlalchemy",
            "dfa_loaded": p.speller._loaded,
            "vocab_size": p.speller.meta.get("vocab_size"),
            "rules_count": len(p.registry.rules),
            "tiroberta_enabled": p.reranker.enabled,
        }

    @app.get("/", include_in_schema=False)
    def index():
        ui_index = UI_DIR / "index.html"
        return FileResponse(ui_index if ui_index.exists() else (STATIC_DIR / "index.html"))

    return app


app = create_app()
