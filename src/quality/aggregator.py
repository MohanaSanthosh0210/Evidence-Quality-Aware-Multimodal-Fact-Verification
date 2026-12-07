"""Stage 5: Quality-Aware Evidence Aggregation (Scoring, Weighting, Filtering, Selection)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.config import CLAIM_IMAGES_DIR, SPLIT_CONFIG, ensure_pipeline_dir, extract_domain, normalize_url
from src.quality.issue_diagnosis import NLIScorer, diagnose_claim_issues
from src.quality.scorers import (
    score_cross_modal_consistency,
    score_factual_sufficiency,
    score_relevance,
    score_source_credibility,
)
from src.retrieval.visual_retrieval import CLIPEncoder, _safe_open_image


def compute_composite_quality(q_rel: float, q_suf: float, q_cred: float, q_cmc: float, has_claim_image: bool) -> float:
    """Compute Stage 5 composite evidence quality weight w_i in [0, 1]."""
    if has_claim_image:
        w = 0.38 * q_rel + 0.24 * q_suf + 0.20 * q_cred + 0.18 * q_cmc
    else:
        # Renormalize text-only weights cleanly
        w = (0.38 * q_rel + 0.24 * q_suf + 0.20 * q_cred) / 0.82
    return round(max(0.0, min(1.0, w)), 6)


def run_quality_and_diagnosis_pipeline(
    split: str,
    hybrid_jsonl: Path,
    top_m_select: int = 5,
    min_rel_filter: float = 0.18,
    force: bool = False,
) -> dict:
    """Execute Stages 3, 4, and 5 for a split and save aggregated bundles + claim diagnostics."""
    cfg = SPLIT_CONFIG[split]
    pipe_dir = ensure_pipeline_dir()
    out_dir = pipe_dir / "quality"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_jsonl = out_dir / f"stage3_5_quality_bundle_{split}.jsonl"
    diag_csv = out_dir / f"stage3_5_claim_diagnostics_{split}.csv"
    summary_path = out_dir / f"stage3_5_{split}_summary.json"

    if bundle_jsonl.exists() and diag_csv.exists() and summary_path.exists() and not force:
        with summary_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("completed"):
            print(f"[Quality:{split}] Using cached output: {bundle_jsonl}")
            return existing

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    # Load Stage 1 availability
    avail_map: dict[int, dict] = {}
    avail_csv = pipe_dir / f"stage1_availability_{split}.csv"
    with avail_csv.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            avail_map[int(row["claim_id"])] = row

    # Load Stage 2 visual summary if present
    vis_map: dict[int, dict] = {}
    vis_csv = pipe_dir / "visual_retrieval" / f"visual_{split}_claim_summary.csv"
    if vis_csv.exists():
        with vis_csv.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                vis_map[int(row["claim_id"])] = row

    # Load Stage 2 hybrid retrieved evidence
    cand_by_claim: dict[int, list[dict]] = defaultdict(list)
    with hybrid_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cand_by_claim[int(rec["claim_id"])].append(rec)

    nli = NLIScorer()
    try:
        clip = CLIPEncoder()
        clip_available = True
    except Exception as exc:
        print(f"[Quality:{split}] CLIP unavailable ({exc}); skipping CLIP text-image similarity.")
        clip = None
        clip_available = False

    # Pre-encode claim images once for claim_image <-> evidence_text CLIP consistency
    claim_img_vecs: dict[int, object] = {}
    if clip_available and clip is not None:
        for cid, item in enumerate(claims):
            imgs = []
            for name in item.get("claim_images", []) or []:
                im = _safe_open_image(CLAIM_IMAGES_DIR / name)
                if im is not None:
                    imgs.append(im)
            if imgs:
                claim_img_vecs[cid] = clip.encode_images(imgs[:1])[0]

    diag_rows: list[dict] = []
    issue_counts: dict[str, int] = defaultdict(int)

    with bundle_jsonl.open("w", encoding="utf-8") as f_bundle:
        for cid, item in enumerate(claims):
            claim_text = item.get("claim_text", "")
            avail = avail_map.get(cid, {})
            vis = vis_map.get(cid, {})
            has_claim_img = bool(int(avail.get("has_claim_image", 0)))
            cands = sorted(cand_by_claim.get(cid, []), key=lambda x: int(x["rank"]))

            # Batch NLI + CLIP text encodings for this claim's candidates
            premises = [(c.get("evidence_text") or "")[:1400] for c in cands]
            nli_outs = nli.predict_batch(premises, [claim_text] * len(cands), batch_size=16) if cands else []

            clip_sims: list[float | None] = [None] * len(cands)
            if cid in claim_img_vecs and cands:
                ev_t_vecs = clip.encode_texts([p[:280] for p in premises], batch_size=16)
                raw_sims = (ev_t_vecs @ claim_img_vecs[cid]).tolist()
                clip_sims = [float(s) for s in raw_sims]

            scored_items: list[dict] = []
            c_it_sim = float(vis.get("claim_img_text_sim_max", 0.0))
            top1_ii = float(vis.get("top1_clip_img_img", 0.0))

            for c, nli_res, c_ev_sim in zip(cands, nli_outs, clip_sims):
                q_rel = score_relevance(c)
                q_suf, suf_stats = score_factual_sufficiency(claim_text, c.get("evidence_text", ""))
                q_cred, tier = score_source_credibility(c.get("url"), c.get("evidence_text", ""))
                q_cmc = score_cross_modal_consistency(
                    has_claim_image=has_claim_img,
                    claim_img_text_sim=c_it_sim,
                    top1_clip_img_img=top1_ii,
                    clip_claim_img_ev_text_sim=c_ev_sim,
                    collection=c.get("collection", ""),
                )
                comp_w = compute_composite_quality(q_rel, q_suf, q_cred, q_cmc, has_claim_img)

                enriched = {
                    "record_id": c["record_id"],
                    "orig_rank": c["rank"],
                    "url": c.get("url", ""),
                    "normalized_url": normalize_url(c.get("url")) or "",
                    "domain": extract_domain(c.get("url")),
                    "source_tier": tier,
                    "collection": c.get("collection", ""),
                    "q_relevance": q_rel,
                    "q_sufficiency": q_suf,
                    "q_credibility": q_cred,
                    "q_cross_modal": q_cmc,
                    "quality_weight": comp_w,
                    "nli_entailment": round(nli_res["entailment"], 6),
                    "nli_contradiction": round(nli_res["contradiction"], 6),
                    "nli_neutral": round(nli_res["neutral"], 6),
                    "keyword_coverage": suf_stats["keyword_coverage"],
                    "word_count": suf_stats["word_count"],
                    "evidence_text": (c.get("evidence_text") or "")[:2000],
                }
                scored_items.append(enriched)

            # Stage 5 Filtering & Diversity-Aware Top-M Selection
            filtered = [e for e in scored_items if e["q_relevance"] >= min_rel_filter]
            if not filtered and scored_items:
                filtered = scored_items[:top_m_select]

            filtered.sort(key=lambda x: x["quality_weight"], reverse=True)
            selected: list[dict] = []
            seen_urls: set[str] = set()
            for e in filtered:
                u_key = e["normalized_url"] or f"rec_{e['record_id']}"
                if u_key in seen_urls:
                    continue
                seen_urls.add(u_key)
                selected.append(e)
                if len(selected) >= top_m_select:
                    break

            weight_sum = sum(e["quality_weight"] for e in selected) or 1.0
            for idx, e in enumerate(selected, start=1):
                e["selected_rank"] = idx
                e["normalized_weight"] = round(e["quality_weight"] / weight_sum, 6)

            # Stage 4 Issue Diagnosis over scored candidates
            diag = diagnose_claim_issues(item, avail, scored_items, vis)
            for iss in diag["active_issues"]:
                issue_counts[iss] += 1

            bundle_record = {
                "claim_id": cid,
                "label": item.get("label", ""),
                "claim_text": claim_text,
                "availability_status": avail.get("availability_status", ""),
                "diagnosis": diag,
                "selected_evidence": selected,
            }
            f_bundle.write(json.dumps(bundle_record, ensure_ascii=False) + "\n")

            diag_rows.append({
                "claim_id": cid,
                "label": item.get("label", ""),
                "availability_status": avail.get("availability_status", ""),
                "num_candidates": len(scored_items),
                "num_selected": len(selected),
                "mean_q_rel": round(sum(e["q_relevance"] for e in selected) / max(len(selected), 1), 6),
                "mean_q_suf": round(sum(e["q_sufficiency"] for e in selected) / max(len(selected), 1), 6),
                "mean_q_cred": round(sum(e["q_credibility"] for e in selected) / max(len(selected), 1), 6),
                "mean_q_cmc": round(sum(e["q_cross_modal"] for e in selected) / max(len(selected), 1), 6),
                "mean_quality_weight": round(sum(e["quality_weight"] for e in selected) / max(len(selected), 1), 6),
                "weighted_nli_entail": round(sum(e["normalized_weight"] * e["nli_entailment"] for e in selected), 6),
                "weighted_nli_contra": round(sum(e["normalized_weight"] * e["nli_contradiction"] for e in selected), 6),
                "weighted_nli_neutral": round(sum(e["normalized_weight"] * e["nli_neutral"] for e in selected), 6),
                **{k: v for k, v in diag.items() if k != "active_issues"},
                "active_issues": "|".join(diag["active_issues"]),
            })

            if (cid + 1) % 50 == 0 or (cid + 1) == len(claims):
                print(f"[Quality:{split}] Scored & diagnosed {cid + 1}/{len(claims)} claims")

    with diag_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        writer.writeheader()
        writer.writerows(diag_rows)

    summary = {
        "completed": True,
        "split": split,
        "claims_processed": len(claims),
        "issue_flag_counts": dict(issue_counts),
        "mean_selected_quality": round(sum(r["mean_quality_weight"] for r in diag_rows) / max(len(diag_rows), 1), 6),
        "bundle_jsonl": str(bundle_jsonl),
        "diagnostics_csv": str(diag_csv),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
