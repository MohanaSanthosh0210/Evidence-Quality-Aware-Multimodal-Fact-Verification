"""SigLIP retrieval over image-related text evidence with URL-level ranking."""

from __future__ import annotations

import csv
import html
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from transformers import PreTrainedTokenizerBase

from src.config import CLAIM_IMAGES_DIR, SPLIT_CONFIG, ensure_pipeline_dir, normalize_url
from src.retrieval.visual_retrieval import (
    SIGLIP_MODEL_NAME,
    SigLIPEncoder,
    _safe_open_image,
)

CHUNK_TOKEN_LIMIT = 60
TOP_URLS = 5
TOP_CHUNKS_PER_URL = 3
ENCODE_BATCH_SIZE = 128


def _clean_text(value: str | None) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", html.unescape(str(value))).strip()


def _token_aware_chunks(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    max_tokens: int = CHUNK_TOKEN_LIMIT,
) -> list[str]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    return [
        chunk
        for start in range(0, len(token_ids), max_tokens)
        if (chunk := tokenizer.decode(
            token_ids[start : start + max_tokens],
            clean_up_tokenization_spaces=True,
        ).strip())
    ]


def _retain_top_chunks(
    chunks_by_url: dict[str, list[dict[str, Any]]],
    url_key: str,
    candidate: dict[str, Any],
) -> None:
    best = chunks_by_url[url_key]
    best.append(candidate)
    best.sort(key=lambda item: (-item["chunk_similarity"], item["record_id"]))
    del best[TOP_CHUNKS_PER_URL:]


def run_siglip_image_related_retrieval(
    split: str,
    encoder: SigLIPEncoder,
    force: bool = False,
) -> dict:
    """Retrieve top image-related-text URLs using claim text and claim images.

    Generated verification questions are not yet available in this project, so the
    inference query uses the claim text rather than the dataset's gold questions.
    """
    if split not in SPLIT_CONFIG:
        raise ValueError(f"Unsupported split: {split}")

    cfg = SPLIT_CONFIG[split]
    out_dir = ensure_pipeline_dir() / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_csv = out_dir / f"siglip_image_related_{split}_top{TOP_URLS}.csv"
    summary_path = out_dir / f"siglip_image_related_{split}_summary.json"

    expected_method = {
        "model": SIGLIP_MODEL_NAME,
        "chunk_token_limit": CHUNK_TOKEN_LIMIT,
        "top_urls": TOP_URLS,
        "top_chunks_per_url": TOP_CHUNKS_PER_URL,
        "query_text_source": "claim_plus_image_question",
    }
    if output_csv.is_file() and summary_path.is_file() and not force:
        with summary_path.open("r", encoding="utf-8") as file:
            existing = json.load(file)
        if existing.get("completed") and all(
            existing.get(key) == value for key, value in expected_method.items()
        ):
            print(f"[SigLIP:{split}] Using cached output: {output_csv}")
            return existing

    if not encoder.available or encoder.processor is None:
        raise RuntimeError(
            f"SigLIP weights are required for image-related retrieval ({SIGLIP_MODEL_NAME})."
        )

    if not cfg["sqlite_path"].is_file():
        raise FileNotFoundError(cfg["sqlite_path"])
    with cfg["json_path"].open("r", encoding="utf-8") as file:
        claims = json.load(file)

    tokenizer: PreTrainedTokenizerBase = encoder.processor.tokenizer
    connection = sqlite3.connect(f"file:{cfg['sqlite_path'].as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    fieldnames = [
        "split",
        "claim_id",
        "url_rank",
        "url",
        "normalized_url",
        "url_score",
        "chunk_rank",
        "chunk_similarity",
        "record_id",
        "retrieved_chunk",
    ]
    output_rows: list[dict] = []
    claims_with_query_images = 0
    claims_with_results = 0
    total_chunks_scored = 0

    q_image_map: dict[int, str] = {}
    q_path = ensure_pipeline_dir() / f"questions_{split}.jsonl"
    if q_path.is_file():
        with q_path.open("r", encoding="utf-8") as fq:
            for line in fq:
                q_rec = json.loads(line)
                img_qs = [q["question"] for q in q_rec.get("questions", []) if q.get("type") == "image"]
                if img_qs:
                    q_image_map[int(q_rec["claim_id"])] = " ".join(img_qs)

    try:
        for claim_id, claim in enumerate(claims):
            claim_images = []
            for image_name in claim.get("claim_images", []) or []:
                image = _safe_open_image(CLAIM_IMAGES_DIR / image_name)
                if image is not None:
                    claim_images.append(image)
            if not claim_images:
                continue
            claims_with_query_images += 1

            query_text = claim.get("claim_text", "")
            if claim_id in q_image_map:
                query_text = f"{query_text} {q_image_map[claim_id]}".strip()
            text_vec = encoder.encode_texts([query_text])[0]
            image_vecs = encoder.encode_images(claim_images)
            joint_query = (text_vec + np.mean(image_vecs, axis=0)) / 2.0
            query_norm = float(np.linalg.norm(joint_query))
            if query_norm == 0.0:
                continue
            joint_query = joint_query / query_norm

            chunks_by_url: dict[str, list[dict[str, Any]]] = defaultdict(list)
            batch_texts: list[str] = []
            batch_metadata: list[dict[str, Any]] = []

            def score_batch() -> None:
                nonlocal total_chunks_scored
                if not batch_texts:
                    return
                embeddings = encoder.encode_texts(batch_texts)
                similarities = embeddings @ joint_query
                total_chunks_scored += len(batch_texts)
                for metadata, similarity in zip(batch_metadata, similarities):
                    _retain_top_chunks(
                        chunks_by_url,
                        metadata["normalized_url"],
                        {
                            **metadata,
                            "chunk_similarity": float(similarity),
                        },
                    )
                batch_texts.clear()
                batch_metadata.clear()

            rows = connection.execute(
                """
                SELECT id, url, extracted_text
                FROM retrieval_evidence
                WHERE claim_id = ?
                  AND collection = 'image_related_text'
                  AND url IS NOT NULL
                  AND length(trim(url)) > 0
                  AND extracted_text IS NOT NULL
                  AND length(trim(extracted_text)) > 0
                ORDER BY id
                """,
                (str(claim_id),),
            )
            for record_id, url, extracted_text in rows:
                normalized_url = normalize_url(url)
                if not normalized_url:
                    continue
                for chunk_text in _token_aware_chunks(_clean_text(extracted_text), tokenizer):
                    batch_texts.append(chunk_text)
                    batch_metadata.append({
                        "normalized_url": normalized_url,
                        "url": url,
                        "record_id": int(record_id),
                        "retrieved_chunk": chunk_text,
                    })
                    if len(batch_texts) >= ENCODE_BATCH_SIZE:
                        score_batch()
            score_batch()

            ranked_urls = []
            for normalized_url, chunks in chunks_by_url.items():
                chunks.sort(key=lambda item: (-item["chunk_similarity"], item["record_id"]))
                ranked_urls.append((
                    float(np.mean([item["chunk_similarity"] for item in chunks])),
                    normalized_url,
                    chunks,
                ))
            ranked_urls.sort(key=lambda item: (-item[0], item[1]))

            for url_rank, (url_score, normalized_url, chunks) in enumerate(
                ranked_urls[:TOP_URLS],
                start=1,
            ):
                for chunk_rank, chunk in enumerate(chunks, start=1):
                    output_rows.append({
                        "split": split,
                        "claim_id": claim_id,
                        "url_rank": url_rank,
                        "url": chunk["url"],
                        "normalized_url": normalized_url,
                        "url_score": round(url_score, 6),
                        "chunk_rank": chunk_rank,
                        "chunk_similarity": round(chunk["chunk_similarity"], 6),
                        "record_id": chunk["record_id"],
                        "retrieved_chunk": chunk["retrieved_chunk"],
                    })
            claims_with_results += int(bool(ranked_urls))
            if (claim_id + 1) % 50 == 0 or claim_id + 1 == len(claims):
                print(f"[SigLIP:{split}] Retrieved image-related text for {claim_id + 1}/{len(claims)} claims")
    finally:
        connection.close()

    with output_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    summary = {
        "completed": True,
        "split": split,
        **expected_method,
        "claims_total": len(claims),
        "claims_with_query_images": claims_with_query_images,
        "claims_with_results": claims_with_results,
        "chunks_scored": total_chunks_scored,
        "rows_written": len(output_rows),
        "output_csv": str(output_csv),
    }
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary
