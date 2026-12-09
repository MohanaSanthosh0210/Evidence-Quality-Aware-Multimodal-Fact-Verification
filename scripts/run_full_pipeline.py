from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent


def _run(script_name: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(SCRIPTS_DIR / script_name)]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Evidence-Quality-Aware Multimodal Fact Verification pipeline.")
    parser.add_argument("--splits", nargs="+", default=["val", "train"], choices=["val", "train"])
    parser.add_argument("--skip-visual", action="store_true", help="Skip SigLIP image/visual retrieval.")
    parser.add_argument("--max-visual-per-claim", type=int, default=8, help="Cap SigLIP image encoding per claim after dHash pre-ranking (0 = all).")
    parser.add_argument("--dense-prefilter-n", type=int, default=150, help="Two-stage BM25->Dense candidate cap for Val (0 = full memmap).")
    parser.add_argument("--force", action="store_true", help="Recompute cached intermediate outputs.")
    args = parser.parse_args()

    _run("run_phase1_val_and_availability.py")

    p2_args = [
        "--splits", *args.splits,
        "--max-visual-per-claim", str(args.max_visual_per_claim),
        "--dense-prefilter-n", str(args.dense_prefilter_n),
    ]
    if args.skip_visual:
        p2_args.append("--skip-visual")
    if args.force:
        p2_args.append("--force")
    _run("run_phase2_multimodal_retrieval.py", p2_args)

    p3_args = ["--splits", *args.splits]
    if args.force:
        p3_args.append("--force")
    _run("run_phase3_quality_and_diagnosis.py", p3_args)

    _run("run_phase4_verify_and_abstain.py")
    _run("run_phase5_evaluate_and_ablate.py")

    print("\n=== ALL PHASES (1-5) COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
