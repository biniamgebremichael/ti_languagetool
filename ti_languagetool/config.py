"""Application configuration supporting env vars, Cloud Run/Firestore, and languagetool.config."""

import os
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import quote_plus

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_lt_properties(config_path: Path) -> Dict[str, str]:
    """Parse Java .properties / LanguageTool languagetool.config file."""
    props: Dict[str, str] = {}
    if not config_path.exists():
        return props
    for raw in config_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
        elif ":" in line:
            k, v = line.split(":", 1)
        else:
            continue
        props[k.strip()] = v.strip()
    return props


def jdbc_to_sqlalchemy_url(
    db_url: str,
    username: Optional[str] = None,
    password: Optional[str] = None,
    driver: Optional[str] = None,
) -> str:
    """Convert LanguageTool JDBC dbUrl/dbUsername/dbPassword/dbDriver to a SQLAlchemy URL."""
    url = db_url.strip()
    if not url.startswith("jdbc:"):
        return url

    rest = url[len("jdbc:") :]
    if ":" not in rest:
        raise ValueError(f"Unsupported JDBC URL format: {db_url}")
    scheme, remainder = rest.split(":", 1)
    scheme_l = scheme.lower()

    if scheme_l in ("mysql", "mariadb"):
        sa_scheme = "mysql+pymysql"
    elif scheme_l in ("postgresql", "postgres"):
        sa_scheme = "postgresql+psycopg"
    elif scheme_l == "sqlite":
        path_part = remainder.lstrip("/")
        return f"sqlite:///{path_part}"
    else:
        raise ValueError(f"Unsupported JDBC scheme '{scheme}' (driver={driver})")

    # remainder looks like //host:port/dbname?params
    if not remainder.startswith("//"):
        raise ValueError(f"Expected '//' after JDBC scheme in '{db_url}'")
    authority_and_path = remainder[2:]

    creds = ""
    if username:
        user_enc = quote_plus(username)
        if password is not None:
            pw_enc = quote_plus(password)
            creds = f"{user_enc}:{pw_enc}@"
        else:
            creds = f"{user_enc}@"

    # Default charset=utf8mb4 for MySQL/MariaDB if no query string specifies charset
    if sa_scheme == "mysql+pymysql" and "charset=" not in authority_and_path:
        sep = "&" if "?" in authority_and_path else "?"
        authority_and_path = f"{authority_and_path}{sep}charset=utf8mb4"

    return f"{sa_scheme}://{creds}{authority_and_path}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Tigrinya LanguageTool API"
    app_version: str = "0.1.0"
    lt_config_file: Optional[Path] = None
    db_backend: str = "auto"  # auto | firestore | sqlalchemy
    database_url: str = "sqlite:///./ti_languagetool.db"
    firestore_project_id: Optional[str] = None
    firestore_database: str = "(default)"
    firestore_words_cache_ttl_sec: int = 30
    jwt_secret: str = "dev-secret-change-in-production-min-32-chars"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 10080

    # Outbound email verification (Google SMTP or compatible relay)
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    smtp_user: str = ""
    smtp_password: str = ""
    mail_from: str = ""
    app_public_url: str = ""
    email_verification_ttl_minutes: int = 1440

    data_dir: Path = PROJECT_ROOT / "data"
    max_text_length: int = 50000
    default_max_suggestions: int = 10
    cors_allow_origins: str = "*"
    tiroberta_api_url: Optional[str] = None
    tiroberta_timeout_seconds: float = 2.5

    def resolve_db_backend(self, database_url_override: Optional[str] = None) -> str:
        """Return 'firestore' or 'sqlalchemy' based on explicit config or Cloud Run env."""
        if database_url_override and self.db_backend.lower() != "firestore":
            return "sqlalchemy"
        explicit = (self.db_backend or "auto").strip().lower()
        if explicit in ("firestore", "sqlalchemy"):
            return explicit
        if os.getenv("K_SERVICE") or self.firestore_project_id:
            return "firestore"
        return "sqlalchemy"

    def apply_lt_config(self, config_path: Optional[Path] = None) -> "Settings":
        """Overlay settings from languagetool.config when present."""
        cfg = config_path or self.lt_config_file or (PROJECT_ROOT / "languagetool.config")
        if not cfg or not Path(cfg).exists():
            return self
        props = parse_lt_properties(Path(cfg))
        if "maxTextLength" in props:
            self.max_text_length = int(props["maxTextLength"])
        if "maxTextLengthAnonymous" in props:
            self.max_text_length = int(props["maxTextLengthAnonymous"])
        if "tirobertaApiUrl" in props and not self.tiroberta_api_url:
            self.tiroberta_api_url = props["tirobertaApiUrl"]
        if "dbUrl" in props and not os.getenv("DATABASE_URL") and self.resolve_db_backend() != "firestore":
            self.database_url = jdbc_to_sqlalchemy_url(
                props["dbUrl"],
                username=props.get("dbUsername"),
                password=props.get("dbPassword"),
                driver=props.get("dbDriver"),
            )
        return self


settings = Settings().apply_lt_config()
