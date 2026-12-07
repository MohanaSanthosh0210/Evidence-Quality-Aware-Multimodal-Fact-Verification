"""Stage 3: Evidence Quality Assessment across 4 dimensions.

1. Relevance (Q_rel): Cross-encoder + Dense + BM25 calibrated relevance
2. Factual Sufficiency (Q_suf): Non-boilerplate info density, entity/number coverage
3. Source Credibility (Q_cred): Canonical domain reputation + error/boilerplate penalty
4. Cross-Modal Consistency (Q_cmc): CLIP image-text and image-image consistency
"""

from __future__ import annotations

import math
import re
from urllib.parse import urlsplit

from src.config import extract_domain, normalize_url

HIGH_CREDIBILITY_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "afp.com", "npr.org",
    "nytimes.com", "washingtonpost.com", "theguardian.com", "wsj.com", "ft.com",
    "economist.com", "pbs.org", "abcnews.go.com", "cbsnews.com", "nbcnews.com",
    "cnn.com", "aljazeera.com", "dw.com", "france24.com", "rfi.fr",
    "thehindu.com", "indianexpress.com", "indiatoday.in", "ndtv.com",
    "timesofindia.indiatimes.com", "hindustantimes.com", "onmanorama.com",
    "wikipedia.org", "en.wikipedia.org", "britannica.com", "wikidata.org",
    "snopes.com", "politifact.com", "factcheck.org", "fullfact.org",
    "leadstories.com", "checkyourfact.com", "verafiles.org", "boomlive.in",
    "altnews.in", "vishvasnews.com", "newschecker.in", "factly.in",
    "sochfactcheck.com", "factcrescendo.com", "thequint.com", "usatoday.com",
    "who.int", "un.org", "nasa.gov", "cdc.gov", "europa.eu",
}

SOCIAL_OR_UGC_DOMAINS = {
    "x.com", "twitter.com", "facebook.com", "m.facebook.com", "instagram.com",
    "tiktok.com", "youtube.com", "youtu.be", "reddit.com", "threads.net",
    "pinterest.com", "tumblr.com", "blogspot.com", "wordpress.com", "medium.com",
}

BOILERPLATE_PHRASES = (
    "enable javascript", "please turn on javascript", "403 forbidden",
    "404 not found", "page not found", "access denied", "cloudflare",
    "verify you are human", "accept all cookies", "cookie policy",
    "subscribe to continue", "sign in to continue", "wayback machine",
)

STOPWORDS_SUF = {
    "the", "and", "for", "that", "this", "with", "from", "was", "were", "are",
    "have", "has", "had", "not", "but", "into", "over", "after", "about", "what",
    "when", "where", "which", "who", "will", "they", "their", "them", "been",
}


def _sigmoid(x: float) -> float:
    x_clamped = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def score_relevance(item: dict) -> float:
    """Compute Relevance Q_rel in [0, 1] from hybrid retrieval signals."""
    rerank = _sigmoid(float(item.get("rerank_score", 0.0)))
    dense = max(0.0, min(1.0, float(item.get("dense_score", 0.0))))
    bm25_raw = max(0.0, float(item.get("bm25_score", 0.0)))
    bm25_norm = bm25_raw / (bm25_raw + 10.0) if bm25_raw > 0 else 0.0
    rel = 0.60 * rerank + 0.25 * dense + 0.15 * bm25_norm
    return round(max(0.0, min(1.0, rel)), 6)


def score_factual_sufficiency(claim_text: str, evidence_text: str) -> tuple[float, dict]:
    """Compute Factual Sufficiency Q_suf in [0, 1] and auxiliary coverage stats."""
    text = (evidence_text or "").strip()
    if not text:
        return 0.0, {"word_count": 0, "keyword_coverage": 0.0, "number_coverage": 0.0, "boilerplate_hits": 0}

    lower = text.lower()
    boilerplate_hits = sum(1 for p in BOILERPLATE_PHRASES if p in lower)

    words = re.findall(r"[a-zA-Z0-9]+", lower)
    word_count = len(words)
    length_score = min(1.0, math.log1p(word_count) / math.log1p(250))

    unique_ratio = len(set(words)) / max(word_count, 1)
    diversity_score = min(1.0, unique_ratio / 0.55) if word_count >= 15 else 0.3 * unique_ratio

    # Claim content-word & numeric overlap
    claim_tokens = [w for w in re.findall(r"[a-zA-Z0-9]+", claim_text.lower()) if len(w) > 2 and w not in STOPWORDS_SUF]
    claim_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", claim_text))
    ev_token_set = set(words)

    kw_cov = (sum(1 for t in claim_tokens if t in ev_token_set) / len(claim_tokens)) if claim_tokens else 0.5
    num_cov = (sum(1 for n in claim_nums if n in lower) / len(claim_nums)) if claim_nums else 0.5

    # Concrete sentences check (>= 6 words)
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", text) if len(s.split()) >= 6]
    sent_score = min(1.0, len(sentences) / 5.0)

    raw_suf = 0.30 * length_score + 0.15 * diversity_score + 0.30 * kw_cov + 0.10 * num_cov + 0.15 * sent_score
    penalty = min(0.65, 0.22 * boilerplate_hits)
    suf = max(0.0, min(1.0, raw_suf * (1.0 - penalty)))
    return round(suf, 6), {
        "word_count": word_count,
        "keyword_coverage": round(kw_cov, 4),
        "number_coverage": round(num_cov, 4),
        "boilerplate_hits": boilerplate_hits,
    }


def score_source_credibility(url: str | None, evidence_text: str | None) -> tuple[float, str]:
    """Compute Source Credibility Q_cred in [0, 1] and domain tier label."""
    norm = normalize_url(url)
    if not norm:
        return 0.15, "invalid_url"

    domain = extract_domain(norm)
    lower_txt = (evidence_text or "").lower()
    is_error_page = any(p in lower_txt[:600] for p in ("403 forbidden", "404 not found", "page not found", "access denied"))

    if domain in HIGH_CREDIBILITY_DOMAINS or domain.endswith(".gov") or domain.endswith(".edu") or domain.endswith(".ac.uk") or domain.endswith(".gov.in"):
        base = 0.90
        tier = "high_trust"
    elif any(domain.endswith("." + d) for d in HIGH_CREDIBILITY_DOMAINS):
        base = 0.85
        tier = "high_trust"
    elif domain in SOCIAL_OR_UGC_DOMAINS or any(domain.endswith("." + d) for d in SOCIAL_OR_UGC_DOMAINS):
        base = 0.35
        tier = "social_ugc"
    else:
        # Check URL structural professionalism (article path vs bare domain/query spam)
        path = urlsplit(norm).path
        base = 0.62 if len(path) > 8 else 0.48
        tier = "general_web"

    if is_error_page:
        base = min(base, 0.20)
        tier = "broken_page"

    return round(base, 6), tier


def score_cross_modal_consistency(
    has_claim_image: bool,
    claim_img_text_sim: float,
    top1_clip_img_img: float,
    clip_claim_img_ev_text_sim: float | None,
    collection: str,
) -> float:
    """Compute Cross-Modal Consistency Q_cmc in [0, 1]."""
    if not has_claim_image:
        return 0.50

    # Map CLIP cosine similarities (typically ~0.15 to 0.35 for text-img, ~0.60 to 0.98 for img-img) into [0, 1]
    c_it = max(0.0, min(1.0, (claim_img_text_sim - 0.12) / 0.22))
    ev_ii = max(0.0, min(1.0, (top1_clip_img_img - 0.45) / 0.45)) if top1_clip_img_img > 0 else 0.35
    if clip_claim_img_ev_text_sim is not None:
        ev_it = max(0.0, min(1.0, (clip_claim_img_ev_text_sim - 0.12) / 0.22))
    else:
        ev_it = 0.50

    coll_bonus = 0.08 if collection == "image_related_text" else 0.0
    cmc = 0.30 * c_it + 0.35 * ev_ii + 0.35 * ev_it + coll_bonus
    return round(max(0.0, min(1.0, cmc)), 6)
