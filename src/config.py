"""Canonical paths, dataset metadata, and shared normalization helpers."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit


import os

PROJECT_ROOT = Path(
    os.environ.get(
        "AVERIMATEC_PROJECT_ROOT",
        Path(__file__).resolve().parent.parent
    )
).expanduser().resolve()

DATA_DIR = Path(
    os.environ.get(
        "AVERIMATEC_DATA_DIR",
        PROJECT_ROOT / "data"
    )
).expanduser().resolve()

RAW_DIR = DATA_DIR / "raw" / "AVerImaTeC_Shared_Task"
KS_DIR = RAW_DIR / "Knowledge_Store"
PROCESSED_DIR = DATA_DIR / "processed"
PIPELINE_DIR = PROCESSED_DIR / "pipeline"

CLAIM_IMAGES_DIR = RAW_DIR / "images"

SPLIT_CONFIG = {
    "train": {
        "json_path": RAW_DIR / "train.json",
        "expected_claims": 793,
        "text_root": KS_DIR / "train" / "text_related",
        "text_collections": {
            "image_related_text": KS_DIR / "train" / "text_related" / "image_related_store_text_train",
            "text_related_text": KS_DIR / "train" / "text_related" / "text_related_store_text_train",
        },
        "image_evidence_dir": KS_DIR / "train" / "image_related" / "image_related_store_image_train",
        "sqlite_path": PROCESSED_DIR / "unified_evidence_index" / "run_20261106_211611" / "unified_training_evidence.sqlite3",
    },
    "val": {
        "json_path": RAW_DIR / "val.json",
        "expected_claims": 152,
        "text_root": KS_DIR / "converted_datastore" / "text_related",
        "text_collections": {
            "image_related_text": KS_DIR / "converted_datastore" / "text_related" / "image_related_store_text_val",
            "text_related_text": KS_DIR / "converted_datastore" / "text_related" / "text_related_store_text_val",
        },
        "image_evidence_dir": KS_DIR / "converted_datastore" / "image_related" / "image_related_store_image_val",
        "sqlite_path": PROCESSED_DIR / "unified_evidence_index" / "val" / "unified_val_evidence.sqlite3",
    },
}

LABELS = [
    "Refuted",
    "Supported",
    "Not Enough Evidence",
    "Conflicting Evidence/Cherrypicking",
]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(LABELS)}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

PLACEHOLDER_URLS = {
    "", "none", "null", "metadata", "unknown", "n/a", "na", "not available"
}
TRACKING_QUERY_KEYS = {
    "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "ref", "source"
}
WAYBACK_HOSTS = {"web.archive.org", "www.web.archive.org"}


def ensure_pipeline_dir() -> Path:
    """Create and return the pipeline output directory."""
    PIPELINE_DIR.mkdir(parents=True, exist_ok=True)
    return PIPELINE_DIR


def unwrap_wayback_url(url: str) -> str:
    """Unwrap archived Wayback Machine URLs to their original target URL when possible."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return url
    if parsed.netloc.lower() not in WAYBACK_HOSTS:
        return url
    match = re.match(r"^/web/\d+(?:[a-z_]+)?/(https?://.+)$", parsed.path, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    match_no_scheme = re.match(r"^/web/\d+(?:[a-z_]+)?/([^/]+\..+)$", parsed.path, flags=re.IGNORECASE)
    if match_no_scheme:
        return "https://" + match_no_scheme.group(1)
    return url


def normalize_url(value: str | None) -> str | None:
    """Normalize a source or evidence URL for canonical matching and domain extraction."""
    if not isinstance(value, str):
        return None
    raw = unquote(value).strip()
    if raw.lower() in PLACEHOLDER_URLS:
        return None
    raw = unwrap_wayback_url(raw)
    if raw.startswith("//"):
        raw = "https:" + raw
    elif not re.match(r"^https?://", raw, flags=re.IGNORECASE):
        host_part = raw.split("/")[0].split("?")[0]
        if "." not in host_part:
            return None
        raw = "https://" + raw
    try:
        parts = urlsplit(raw)
    except ValueError:
        return None
    netloc = parts.netloc.lower().strip()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    if not netloc or "." not in netloc:
        return None
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_KEYS and not k.lower().startswith("utm_")
    ]
    query = urlencode(sorted(filtered_query))
    return urlunsplit(("https", netloc, path, query, ""))


def extract_domain(url: str | None) -> str:
    """Return normalized registered/host domain for a URL, or empty string."""
    norm = normalize_url(url)
    if not norm:
        return ""
    try:
        return urlsplit(norm).netloc.lower()
    except ValueError:
        return ""
