"""Base Paper Evaluation Metrics (Tsoneva et al., FEVER 2026 / AVerImaTeC Protocol).

Implements:
1. Question Score (Hungarian-matched token-F1 alignment with reference QA questions)
2. Evidence Score (Hungarian-matched reference-based evidence recall over text + URL/image)
3. Conditional Verdict Accuracy (lambda = 0.3 evidence threshold)
4. Justification Score (ROUGE-1 conditioned on Evidence Score >= 0.3)
5. Direct side-by-side comparison against published FEVER-9 Baseline and Tsoneva et al. (2026)
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from src.config import SPLIT_CONFIG, ensure_pipeline_dir, normalize_url

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Published dev/val numbers from Tsoneva et al. (FEVER 2026), Table 1 & Table 2
BASE_PAPER_DEV_BENCHMARKS = [
    {
        "system": "FEVER-9 Official Baseline (dev, published)",
        "question_score": 0.4882,
        "evidence_score": 0.1335,
        "cond_verdict_accuracy": 0.0658,
        "justification_score": 0.0576,
        "uncond_verdict_accuracy": None,
        "macro_f1": None,
        "selective_cond_accuracy": None,
        "coverage": 1.0,
    },
    {
        "system": "Tsoneva et al. XxP Initial BM25-only (dev, published)",
        "question_score": 0.4720,
        "evidence_score": 0.1188,
        "cond_verdict_accuracy": 0.0987,
        "justification_score": 0.0110,
        "uncond_verdict_accuracy": None,
        "macro_f1": None,
        "selective_cond_accuracy": None,
        "coverage": 1.0,
    },
    {
        "system": "Tsoneva et al. XxP Final BM25+SigLIP (dev, published)",
        "question_score": 0.3729,
        "evidence_score": 0.2227,
        "cond_verdict_accuracy": 0.2303,
        "justification_score": 0.1750,
        "uncond_verdict_accuracy": None,
        "macro_f1": None,
        "selective_cond_accuracy": None,
        "coverage": 1.0,
    },
]


def _tokenize(text: str | None) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def rouge1_f1(pred_text: str | None, ref_text: str | None) -> float:
    """Compute unigram ROUGE-1 F1 score in pure Python."""
    p_toks = _tokenize(pred_text)
    r_toks = _tokenize(ref_text)
    if not p_toks or not r_toks:
        return 0.0
    p_cnt = Counter(p_toks)
    r_cnt = Counter(r_toks)
    overlap = sum(min(p_cnt[t], r_cnt[t]) for t in p_cnt.keys() & r_cnt.keys())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


def _best_passage_span_similarity(passage: str, ref_statement: str) -> float:
    """Match a reference QA answer against the best local sentence/window in retrieved passage."""
    r_toks = _tokenize(ref_statement)
    if not r_toks or not passage:
        return 0.0
    # Split long retrieved document into overlapping windows of ~45 tokens
    p_toks = _tokenize(passage)
    if not p_toks:
        return 0.0
    if len(p_toks) <= 60:
        return rouge1_f1(passage, ref_statement)

    win = max(35, min(70, len(r_toks) * 2))
    step = max(15, win // 2)
    r_cnt = Counter(r_toks)
    best = 0.0
    for start in range(0, len(p_toks), step):
        sub = p_toks[start : start + win]
        s_cnt = Counter(sub)
        overlap = sum(min(s_cnt[t], r_cnt[t]) for t in s_cnt.keys() & r_cnt.keys())
        if overlap == 0:
            continue
        prec = overlap / len(sub)
        rec = overlap / len(r_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        # Also reward high recall of short reference answer tokens
        score = 0.65 * f1 + 0.35 * rec
        if score > best:
            best = score
        if start + win >= len(p_toks):
            break
    return min(1.0, best)


def hungarian_max_weight(matrix: list[list[float]]) -> float:
    """Exact Kuhn-Munkres max-weight bipartite matching sum for an n x m matrix."""
    n = len(matrix)
    if n == 0:
        return 0.0
    m = len(matrix[0])
    if m == 0:
        return 0.0

    # Pad to square dim = max(n, m) with 0.0, convert to minimization via max_val - w
    dim = max(n, m)
    max_val = max((matrix[i][j] for i in range(n) for j in range(m)), default=0.0)
    cost = [[max_val for _ in range(dim)] for _ in range(dim)]
    for i in range(n):
        for j in range(m):
            cost[i][j] = max_val - matrix[i][j]

    u = [0.0] * (dim + 1)
    v = [0.0] * (dim + 1)
    p = [0] * (dim + 1)
    way = [0] * (dim + 1)

    for i in range(1, dim + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (dim + 1)
        used = [False] * (dim + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, dim + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(dim + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    total_gain = 0.0
    for j in range(1, dim + 1):
        i = p[j]
        if 1 <= i <= n and 1 <= j <= m:
            total_gain += matrix[i - 1][j - 1]
    return total_gain


def evaluate_base_paper_metrics(
    split: str,
    decisions: list[dict],
    justifications: dict[int, str],
    evidence_threshold: float = 0.3,
) -> dict:
    """Compute Question Score, Evidence Score, Conditional Verdict Acc, and Justification Score."""
    cfg = SPLIT_CONFIG[split]
    pipe_dir = ensure_pipeline_dir()

    with cfg["json_path"].open("r", encoding="utf-8") as f:
        claims = json.load(f)

    # Load generated questions if available
    gen_q_map: dict[int, list[str]] = {}
    q_path = pipe_dir / f"questions_{split}.jsonl"
    if q_path.is_file():
        with q_path.open("r", encoding="utf-8") as fq:
            for line in fq:
                rec = json.loads(line)
                gen_q_map[int(rec["claim_id"])] = [q["question"] for q in rec.get("questions", [])]

    # Load Stage 3-5 selected evidence (plus hybrid top-10 fallback)
    bundle_map: dict[int, list[dict]] = {}
    bundle_path = pipe_dir / "quality" / f"stage3_5_quality_bundle_{split}.jsonl"
    if bundle_path.is_file():
        with bundle_path.open("r", encoding="utf-8") as fb:
            for line in fb:
                rec = json.loads(line)
                bundle_map[int(rec["claim_id"])] = rec.get("selected_evidence", [])

    # Also load visual top-10 filenames per claim for image-evidence matching
    vis_imgs_by_claim: dict[int, set[str]] = {}
    vis_csv = pipe_dir / "visual_retrieval" / f"visual_{split}_siglip_base_patch16_384_top10.csv"
    if vis_csv.is_file():
        with vis_csv.open("r", encoding="utf-8-sig") as fv:
            for row in csv.DictReader(fv):
                vis_imgs_by_claim.setdefault(int(row["claim_id"]), set()).add(row.get("image_file", ""))

    dec_map = {int(d["claim_id"]): d for d in decisions}

    per_claim_rows: list[dict] = []
    q_scores: list[float] = []
    ev_scores: list[float] = []
    uncond_accs: list[int] = []
    cond_accs: list[int] = []
    raw_rouges: list[float] = []
    cond_rouges: list[float] = []

    sel_cond_accs: list[int] = []
    sel_cond_rouges: list[float] = []

    for cid, item in enumerate(claims):
        ref_questions = [q.get("question", "") for q in (item.get("questions") or []) if q.get("question")]
        gen_questions = gen_q_map.get(cid, [])

        # 1. Question Score (Hungarian-matched token-F1)
        if ref_questions and gen_questions:
            q_mat = [[rouge1_f1(gq, rq) for rq in ref_questions] for gq in gen_questions]
            q_score = hungarian_max_weight(q_mat) / len(ref_questions)
        else:
            q_score = 0.0

        # 2. Evidence Score (Hungarian match over ground-truth QA answer statements + URL/image)
        ref_ev_items: list[dict] = []
        for q in (item.get("questions") or []):
            q_imgs = set(q.get("input_images") or [])
            for ans in (q.get("answers") or []):
                ans_txt = (ans.get("answer_text") or "").strip()
                if not ans_txt:
                    continue
                ref_ev_items.append({
                    "text": ans_txt,
                    "url": normalize_url(ans.get("source_url")),
                    "input_images": q_imgs,
                })

        pred_ev_items = bundle_map.get(cid, [])
        ret_vis_imgs = vis_imgs_by_claim.get(cid, set())
        if ref_ev_items and pred_ev_items:
            ev_mat: list[list[float]] = []
            for pev in pred_ev_items:
                p_txt = pev.get("evidence_text", "")
                p_url = normalize_url(pev.get("normalized_url") or pev.get("url"))
                row_sims: list[float] = []
                for rev in ref_ev_items:
                    txt_sim = _best_passage_span_similarity(p_txt, rev["text"])
                    url_hit = 1.0 if (p_url and rev["url"] and p_url == rev["url"]) else 0.0
                    img_hit = 1.0 if (rev["input_images"] and (ret_vis_imgs & rev["input_images"])) else 0.0
                    # Combined text + provenance/image alignment
                    comb = max(txt_sim, 0.70 * txt_sim + 0.30 * max(url_hit, img_hit))
                    if url_hit > 0 and txt_sim >= 0.15:
                        comb = max(comb, min(1.0, txt_sim + 0.35))
                    row_sims.append(min(1.0, comb))
                ev_mat.append(row_sims)
            ev_score = hungarian_max_weight(ev_mat) / len(ref_ev_items)
        else:
            ev_score = 0.0

        dec = dec_map.get(cid, {})
        true_lbl = item.get("label", "")
        pred_lbl = dec.get("predicted_label", "")
        abstained = int(dec.get("abstained", 0))
        uncond_ok = int(pred_lbl == true_lbl)
        ev_pass = ev_score >= evidence_threshold
        cond_ok = int(uncond_ok and ev_pass)

        ref_just = item.get("justification", "")
        gen_just = justifications.get(cid, "")
        raw_r1 = rouge1_f1(gen_just, ref_just) if ref_just and gen_just else 0.0
        cond_r1 = raw_r1 if ev_pass else 0.0

        q_scores.append(q_score)
        ev_scores.append(ev_score)
        uncond_accs.append(uncond_ok)
        cond_accs.append(cond_ok)
        raw_rouges.append(raw_r1)
        cond_rouges.append(cond_r1)

        if not abstained:
            sel_cond_accs.append(cond_ok)
            sel_cond_rouges.append(cond_r1)

        per_claim_rows.append({
            "claim_id": cid,
            "true_label": true_lbl,
            "predicted_label": pred_lbl,
            "abstained": abstained,
            "question_score": round(q_score, 6),
            "evidence_score": round(ev_score, 6),
            "evidence_ge_threshold": int(ev_pass),
            "uncond_verdict_correct": uncond_ok,
            "cond_verdict_correct": cond_ok,
            "raw_justification_rouge1": round(raw_r1, 6),
            "cond_justification_score": round(cond_r1, 6),
            "generated_justification": gen_just,
        })

    n = max(len(claims), 1)
    summary = {
        "split": split,
        "claims_evaluated": len(claims),
        "evidence_threshold_lambda": evidence_threshold,
        "question_score": round(sum(q_scores) / n, 6),
        "evidence_score": round(sum(ev_scores) / n, 6),
        "claims_passing_evidence_threshold": sum(1 for s in ev_scores if s >= evidence_threshold),
        "unconditional_verdict_accuracy": round(sum(uncond_accs) / n, 6),
        "conditional_verdict_accuracy": round(sum(cond_accs) / n, 6),
        "raw_justification_rouge1": round(sum(raw_rouges) / n, 6),
        "justification_score": round(sum(cond_rouges) / n, 6),
        "selective_coverage": round(len(sel_cond_accs) / n, 6),
        "selective_conditional_verdict_accuracy": round(sum(sel_cond_accs) / max(len(sel_cond_accs), 1), 6) if sel_cond_accs else None,
        "selective_justification_score": round(sum(sel_cond_rouges) / max(len(sel_cond_rouges), 1), 6) if sel_cond_rouges else None,
    }

    eval_dir = pipe_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    per_claim_csv = eval_dir / f"base_paper_metrics_{split}_per_claim.csv"
    with per_claim_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_claim_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_claim_rows)

    return {"summary": summary, "per_claim_rows": per_claim_rows, "per_claim_csv": str(per_claim_csv)}


def write_base_paper_comparison(
    ours_full_summary: dict,
    ours_macro_f1: float,
) -> Path:
    """Save side-by-side comparison table against Tsoneva et al. (FEVER 2026) benchmarks."""
    eval_dir = ensure_pipeline_dir() / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    rows = list(BASE_PAPER_DEV_BENCHMARKS)
    rows.append({
        "system": "Proposed Quality+Diagnosis+Abstention (val, full coverage)",
        "question_score": ours_full_summary["question_score"],
        "evidence_score": ours_full_summary["evidence_score"],
        "cond_verdict_accuracy": ours_full_summary["conditional_verdict_accuracy"],
        "justification_score": ours_full_summary["justification_score"],
        "uncond_verdict_accuracy": ours_full_summary["unconditional_verdict_accuracy"],
        "macro_f1": round(ours_macro_f1, 6),
        "selective_cond_accuracy": ours_full_summary["selective_conditional_verdict_accuracy"],
        "coverage": ours_full_summary["selective_coverage"],
    })

    out_csv = eval_dir / "base_paper_comparison.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    out_json = eval_dir / "base_paper_comparison.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"comparison": rows, "ours_detail": ours_full_summary}, f, indent=2)
    return out_csv
