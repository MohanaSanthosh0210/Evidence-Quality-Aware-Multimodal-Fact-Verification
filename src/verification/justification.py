"""Stage 6b: Evidence- and Quality-Grounded Justification Generator.

Produces concise 2-4 sentence natural-language justifications grounded in
selected quality-weighted evidence and Stage 4 diagnosed issues, enabling
both explainability and AVerImaTeC / FEVER-9 Justification Score (ROUGE-1).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.config import ensure_pipeline_dir

STOPWORDS_J = {
    "the", "and", "for", "that", "this", "with", "from", "was", "were", "are",
    "have", "has", "had", "not", "but", "into", "over", "after", "about", "what",
    "when", "where", "which", "who", "will", "they", "their", "them", "been",
}


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+", clean)
    return [p.strip() for p in parts if 5 <= len(p.split()) <= 55]


def _score_sentence(sentence: str, claim_tokens: set[str], ev_item: dict, pred_label: str) -> float:
    toks = set(re.findall(r"[a-z0-9]+", sentence.lower()))
    overlap = len(claim_tokens & toks) / max(len(claim_tokens), 1)
    q_w = float(ev_item.get("quality_weight", 0.5))
    ent = float(ev_item.get("nli_entailment", 0.0))
    con = float(ev_item.get("nli_contradiction", 0.0))

    stance_bonus = 0.0
    if pred_label == "Refuted":
        stance_bonus = con
    elif pred_label == "Supported":
        stance_bonus = ent
    elif pred_label == "Conflicting Evidence/Cherrypicking":
        stance_bonus = max(ent, con)
    else:
        stance_bonus = 0.5 * float(ev_item.get("nli_neutral", 0.5))

    return 0.45 * overlap + 0.30 * q_w + 0.25 * stance_bonus


def generate_claim_justification(
    claim_text: str,
    pred_label: str,
    selected_evidence: list[dict],
    diagnosis: dict,
    abstained: bool = False,
) -> str:
    """Generate a concise 2-4 sentence evidence-grounded justification."""
    claim_tokens = {
        t for t in re.findall(r"[a-z0-9]+", (claim_text or "").lower())
        if len(t) > 2 and t not in STOPWORDS_J
    }

    # Gather scored candidate sentences from top quality-selected evidence
    sent_pool: list[tuple[float, str, str, dict]] = []
    for ev in selected_evidence:
        dom = ev.get("domain") or "retrieved web source"
        for sent in _split_sentences(ev.get("evidence_text", "")):
            sc = _score_sentence(sent, claim_tokens, ev, pred_label)
            sent_pool.append((sc, sent, dom, ev))
    sent_pool.sort(key=lambda x: x[0], reverse=True)

    chosen_sents: list[tuple[str, str]] = []
    seen_texts: set[str] = set()

    if pred_label == "Conflicting Evidence/Cherrypicking" and sent_pool:
        # Pick top supporting and top contradicting sentence when available
        ent_pool = [x for x in sent_pool if float(x[3].get("nli_entailment", 0.0)) >= float(x[3].get("nli_contradiction", 0.0))]
        con_pool = [x for x in sent_pool if float(x[3].get("nli_contradiction", 0.0)) > float(x[3].get("nli_entailment", 0.0))]
        for pool in (ent_pool, con_pool, sent_pool):
            for _, sent, dom, _ in pool:
                key = sent[:80].lower()
                if key not in seen_texts:
                    seen_texts.add(key)
                    chosen_sents.append((sent, dom))
                    break
                if len(chosen_sents) >= 2:
                    break
    else:
        for _, sent, dom, _ in sent_pool:
            key = sent[:80].lower()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            chosen_sents.append((sent, dom))
            if len(chosen_sents) >= 2:
                break

    active_issues = [i for i in (diagnosis.get("active_issues") or []) if i]
    parts: list[str] = []

    if pred_label == "Refuted":
        lead = f"The claim that {claim_text.rstrip('.')} is contradicted by retrieved high-quality evidence."
    elif pred_label == "Supported":
        lead = f"The claim that {claim_text.rstrip('.')} is supported by retrieved evidence."
    elif pred_label == "Conflicting Evidence/Cherrypicking":
        lead = f"Retrieved evidence regarding the claim that {claim_text.rstrip('.')} contains conflicting factual accounts."
    else:
        lead = f"Available evidence is insufficient to decisively verify or refute the claim that {claim_text.rstrip('.')}."
    parts.append(lead)

    for sent, dom in chosen_sents[:2]:
        clean_sent = sent.rstrip(".")
        parts.append(f"According to {dom}, {clean_sent[0].lower() + clean_sent[1:] if len(clean_sent) > 1 else clean_sent}.")

    if active_issues:
        parts.append(f"Evidence quality diagnosis flagged {', '.join(active_issues)} issues.")
    if abstained:
        parts.append("Because prediction confidence falls below the calibrated threshold, the system recommends abstention.")

    return " ".join(parts[:4])


def build_split_justifications(
    split: str,
    decisions: list[dict],
) -> dict[int, str]:
    """Generate justifications for all claims in a split using Stage 3-5 quality bundles."""
    pipe_dir = ensure_pipeline_dir()
    bundle_path = pipe_dir / "quality" / f"stage3_5_quality_bundle_{split}.jsonl"
    bundles: dict[int, dict] = {}
    with bundle_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            bundles[int(rec["claim_id"])] = rec

    out: dict[int, str] = {}
    for dec in decisions:
        cid = int(dec["claim_id"])
        b = bundles.get(cid, {})
        out[cid] = generate_claim_justification(
            claim_text=b.get("claim_text", ""),
            pred_label=dec["predicted_label"],
            selected_evidence=b.get("selected_evidence", []),
            diagnosis=b.get("diagnosis", {}),
            abstained=bool(int(dec.get("abstained", 0))),
        )
    return out
