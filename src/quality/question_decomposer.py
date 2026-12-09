"""Stage 1b/2a: Claim Decomposition into Factual Components and Verification Questions.

Aligns with Algorithm 1 (Step 1) of the Dissertation Phase I design and the
modality-typed verification question schema of Tsoneva et al. (FEVER 2026):
decomposes each claim into atomic factual components (entities, dates, locations,
quantities, core assertion) and 3-5 structured text/image verification questions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.config import SPLIT_CONFIG, ensure_pipeline_dir

STOPWORDS_Q = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "it", "its", "as", "shows", "show",
    "photo", "image", "picture", "video", "clip", "depicts", "depict",
}
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
PROPER_PHRASE_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9'-]+(?:\s+[A-Z][a-zA-Z0-9'-]+){0,3})\b")


def extract_factual_components(item: dict) -> dict:
    """Extract verifiable factual components C = {entities, dates, locations, numbers, core}."""
    claim_text = (item.get("claim_text") or "").strip()
    date_meta = str(item.get("date") or "").strip()
    loc_meta = str(item.get("location") or "").strip()

    # Capitalized proper-noun phrases (skip sentence-initial generic words like "Photo")
    raw_phrases = PROPER_PHRASE_RE.findall(claim_text)
    entities: list[str] = []
    seen_ent: set[str] = set()
    for ph in raw_phrases:
        low = ph.lower()
        if low in STOPWORDS_Q or len(ph) < 2:
            continue
        if low not in seen_ent:
            seen_ent.add(low)
            entities.append(ph)

    years = sorted(set(YEAR_RE.findall(claim_text)))
    if date_meta:
        years = sorted(set(years) | set(YEAR_RE.findall(date_meta)))

    numbers = [n for n in dict.fromkeys(NUM_RE.findall(claim_text)) if n not in years]
    locations = [loc_meta] if loc_meta else []

    content_tokens = [
        t for t in re.findall(r"[a-zA-Z0-9]+", claim_text.lower())
        if len(t) > 2 and t not in STOPWORDS_Q
    ]

    # Build atomic component list for Eq. (5.5) Coverage(c, E)
    components: list[dict] = []
    if claim_text:
        components.append({"type": "core_assertion", "text": claim_text, "tokens": content_tokens[:10], "weight": 1.5})
    for ent in entities[:4]:
        components.append({"type": "entity", "text": ent, "tokens": re.findall(r"[a-z0-9]+", ent.lower()), "weight": 1.0})
    for yr in years[:2]:
        components.append({"type": "temporal", "text": yr, "tokens": [yr], "weight": 1.0})
    for loc in locations[:2]:
        components.append({"type": "location", "text": loc, "tokens": re.findall(r"[a-z0-9]+", loc.lower()), "weight": 1.0})
    for num in numbers[:2]:
        components.append({"type": "quantity", "text": num, "tokens": [num.lower()], "weight": 1.0})

    return {
        "entities": entities[:6],
        "years": years[:4],
        "locations": locations[:2],
        "numbers": numbers[:4],
        "components": components,
    }


def generate_verification_questions(item: dict, comp: dict | None = None) -> list[dict]:
    """Generate 3-5 modality-typed verification questions (text vs. image)."""
    claim_text = (item.get("claim_text") or "").strip()
    has_image = bool(item.get("claim_images"))
    comp = comp or extract_factual_components(item)

    questions: list[dict] = []
    qid = 1

    if has_image:
        image_indices = list(range(1, len(item.get("claim_images") or []) + 1))
        ent_hint = f" involving {', '.join(comp['entities'][:2])}" if comp["entities"] else ""
        questions.append({
            "id": qid,
            "question": f"What event, people, or location does the image actually show{ent_hint}, and when was it taken?",
            "type": "image",
            "images": image_indices,
        })
        qid += 1

    # Core factual verification question
    questions.append({
        "id": qid,
        "question": f"What reliable evidence confirms or refutes the claim that {claim_text.rstrip('.')}?",
        "type": "text",
        "images": [],
    })
    qid += 1

    # Entity / attribution question
    if comp["entities"]:
        questions.append({
            "id": qid,
            "question": f"What did {', '.join(comp['entities'][:2])} actually do or state regarding this event?",
            "type": "text",
            "images": [],
        })
        qid += 1

    # Temporal / location / numeric verification question
    if comp["years"] or comp["locations"]:
        ctx = " ".join(comp["locations"][:1] + comp["years"][:2])
        questions.append({
            "id": qid,
            "question": f"Did this event occur in {ctx}, or does the evidence show a different date or place?",
            "type": "text",
            "images": [],
        })
        qid += 1
    elif comp["numbers"]:
        questions.append({
            "id": qid,
            "question": f"Do official records support the figure {', '.join(comp['numbers'][:2])} stated in the claim?",
            "type": "text",
            "images": [],
        })
        qid += 1

    # Ensure at least 3 questions
    if len(questions) < 3:
        questions.append({
            "id": qid,
            "question": f"What is the original source and context of the claim: {claim_text.rstrip('.')}?",
            "type": "text",
            "images": [],
        })

    return questions[:5]


def run_claim_decomposition(split: str, force: bool = False) -> dict:
    """Decompose all claims in a split into factual components & verification questions."""
    cfg = SPLIT_CONFIG[split]
    out_dir = ensure_pipeline_dir()
    out_jsonl = out_dir / f"questions_{split}.jsonl"
    summary_path = out_dir / f"questions_{split}_summary.json"

    if out_jsonl.exists() and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed"):
            print(f"[Decompose:{split}] Using cached output: {out_jsonl}")
            return existing

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    total_questions = 0
    total_components = 0
    with out_jsonl.open("w", encoding="utf-8") as f_out:
        for cid, item in enumerate(claims):
            comp = extract_factual_components(item)
            qs = generate_verification_questions(item, comp)
            total_questions += len(qs)
            total_components += len(comp["components"])
            rec = {
                "claim_id": cid,
                "claim_text": item.get("claim_text", ""),
                "components": comp,
                "questions": qs,
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "completed": True,
        "split": split,
        "claims_total": len(claims),
        "total_components": total_components,
        "total_questions": total_questions,
        "avg_questions_per_claim": round(total_questions / max(len(claims), 1), 3),
        "output_jsonl": str(out_jsonl),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Decompose:{split}] Generated {total_questions} questions ({total_components} components) across {len(claims)} claims.")
    return summary
