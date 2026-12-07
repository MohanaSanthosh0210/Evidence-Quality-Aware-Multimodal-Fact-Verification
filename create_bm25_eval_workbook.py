import csv
import sys
from pathlib import Path
from collections import defaultdict

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter


# --------------------------------------------------
# 1. INPUT AND OUTPUT PATHS
# --------------------------------------------------

INPUT_CSV = Path(
    "data/processed/bm25_retrieval/"
    "run_20261106_221514/"
    "bm25_manual_eval_sample_20.csv"
)

OUTPUT_XLSX = INPUT_CSV.parent / "bm25_manual_eval_top5.xlsx"


# --------------------------------------------------
# 2. READ CSV SAFELY
# --------------------------------------------------

def read_csv_safely(path):

    try:
        csv.field_size_limit(2**31 - 1)
    except OverflowError:
        csv.field_size_limit(10**8)

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def safe_int(value, default=999999):
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return default


# --------------------------------------------------
# 3. LOAD AND SELECT TOP 5 DOCUMENTS PER CLAIM
# --------------------------------------------------

def main():

    if not INPUT_CSV.exists():
        print("ERROR: CSV file not found:")
        print(INPUT_CSV)
        print("\nRun this script from your project folder.")
        sys.exit(1)

    rows = read_csv_safely(INPUT_CSV)

    if not rows:
        print("ERROR: CSV is empty.")
        sys.exit(1)

    required_columns = {
        "claim_id", "rank", "evidence_text"
    }

    missing = required_columns - set(rows[0].keys())

    if missing:
        print("Missing columns:", missing)
        print("Available columns:", list(rows[0].keys()))
        sys.exit(1)

    grouped = defaultdict(list)

    for row in rows:
        claim_id = str(row["claim_id"]).strip()
        grouped[claim_id].append(row)

    selected = []

    for claim_id, documents in grouped.items():

        documents.sort(
            key=lambda x: safe_int(x.get("rank"))
        )

        selected.extend(documents[:5])

    print("Claims selected:", len(grouped))
    print("Documents selected:", len(selected))


    # --------------------------------------------------
    # 4. CREATE EXCEL WORKBOOK
    # --------------------------------------------------

    wb = Workbook()

    ws = wb.active
    ws.title = "Relevance Ratings"

    headers = [
        "claim_id",
        "claim_label",
        "claim_text",
        "rank",
        "bm25_score",
        "url",
        "evidence_text",
        "relevance_rating",
        "notes"
    ]

    ws.append(headers)

    for row in selected:

        ws.append([
            row.get("claim_id", ""),
            row.get("label", ""),
            row.get("claim_text", ""),
            safe_int(row.get("rank"), 0),
            row.get("bm25_score", ""),
            row.get("url", ""),
            row.get("evidence_text", ""),
            "",
            ""
        ])


    # --------------------------------------------------
    # 5. FORMAT WORKSHEET
    # --------------------------------------------------

    header_fill = PatternFill(
        "solid", fgColor="1F4E78"
    )

    for cell in ws[1]:
        cell.font = Font(
            bold=True, color="FFFFFF"
        )
        cell.fill = header_fill
        cell.alignment = Alignment(
            wrap_text=True,
            vertical="center"
        )

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    widths = {
        "A": 12,
        "B": 30,
        "C": 48,
        "D": 8,
        "E": 14,
        "F": 42,
        "G": 72,
        "H": 20,
        "I": 35
    }

    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    for r in range(2, ws.max_row + 1):

        ws.row_dimensions[r].height = 90

        for c in range(1, 10):
            ws.cell(r, c).alignment = Alignment(
                wrap_text=True,
                vertical="top"
            )


    # --------------------------------------------------
    # 6. RELEVANCE RATING DROPDOWN
    # --------------------------------------------------

    rating_validation = DataValidation(
        type="list",
        formula1='"0,1,2"',
        allow_blank=True
    )

    rating_validation.error = (
        "Enter only 0, 1, or 2."
    )

    rating_validation.prompt = (
        "0 = Irrelevant\n"
        "1 = Partially relevant\n"
        "2 = Directly relevant"
    )

    ws.add_data_validation(rating_validation)

    rating_validation.add(
        f"H2:H{ws.max_row}"
    )


    # --------------------------------------------------
    # 7. INSTRUCTIONS SHEET
    # --------------------------------------------------

    guide = wb.create_sheet("Instructions")

    instructions = [
        ["BM25 MANUAL RELEVANCE EVALUATION"],
        ["Purpose",
         "Evaluate whether the retrieved documents are useful for verifying each claim."],
        ["Rating 0",
         "Irrelevant: Does not help verify or refute the specific claim."],
        ["Rating 1",
         "Partially relevant: Related context, but incomplete or indirect."],
        ["Rating 2",
         "Directly relevant: Directly helps verify or refute the claim."],
        ["Important",
         "A document can receive 2 even if it contradicts the claim. Relevance means usefulness for verification, not agreement."],
        ["How to rate",
         "Read the claim and evidence text. Enter 0, 1, or 2 in the relevance_rating column."],
        ["Sample",
         "Up to 5 BM25 results for each of the 20 sampled claims (100 documents)."],
        ["Strict Precision@5",
         "Number of documents rated 2 divided by number of retrieved documents."],
        ["Inclusive Precision@5",
         "Number of documents rated 1 or 2 divided by number of retrieved documents."],
        ["Sampling caveat",
         "The sample intentionally includes minority labels. Its aggregate precision is a diagnostic result, not an unbiased estimate over all 793 claims."]
    ]

    for row in instructions:
        guide.append(row)

    guide.column_dimensions["A"].width = 25
    guide.column_dimensions["B"].width = 110

    for cell in guide[1]:
        cell.font = Font(
            bold=True,
            size=14,
            color="FFFFFF"
        )
        cell.fill = header_fill

    for r in range(2, guide.max_row + 1):

        guide.cell(r, 1).font = Font(bold=True)

        for c in (1, 2):
            guide.cell(r, c).alignment = Alignment(
                wrap_text=True,
                vertical="top"
            )

        guide.row_dimensions[r].height = 45


    # --------------------------------------------------
    # 8. PRECISION@5 SUMMARY SHEET
    # --------------------------------------------------

    summary = wb.create_sheet("P@5 Summary")

    summary.append([
        "claim_id",
        "claim_label",
        "rated_docs",
        "available_docs",
        "strict_relevant",
        "inclusive_relevant",
        "Strict P@5",
        "Inclusive P@5"
    ])

    claim_labels = {}

    for row in selected:
        claim_labels[str(row["claim_id"])] = row.get("label", "")

    claim_ids = sorted(
        claim_labels,
        key=lambda x: int(x) if x.isdigit() else x
    )

    for claim_id in claim_ids:

        r = summary.max_row + 1

        summary.append([
            claim_id,
            claim_labels[claim_id],

            f'=COUNTIFS(\'Relevance Ratings\'!$A:$A,A{r},'
            f'\'Relevance Ratings\'!$H:$H,">=0")',

            f'=COUNTIF(\'Relevance Ratings\'!$A:$A,A{r})',

            f'=COUNTIFS(\'Relevance Ratings\'!$A:$A,A{r},'
            f'\'Relevance Ratings\'!$H:$H,2)',

            f'=COUNTIFS(\'Relevance Ratings\'!$A:$A,A{r},'
            f'\'Relevance Ratings\'!$H:$H,">=1")',

            f'=IF(D{r}=0,"",E{r}/D{r})',

            f'=IF(D{r}=0,"",F{r}/D{r})'
        ])

    # Overall micro average
    total_row = summary.max_row + 1

    summary.append([
        "OVERALL",
        "",
        f"=SUM(C2:C{total_row-1})",
        f"=SUM(D2:D{total_row-1})",
        f"=SUM(E2:E{total_row-1})",
        f"=SUM(F2:F{total_row-1})",
        f'=IF(D{total_row}=0,"",E{total_row}/D{total_row})',
        f'=IF(D{total_row}=0,"",F{total_row}/D{total_row})'
    ])

    # Macro average across claims
    macro_row = summary.max_row + 1

    summary.append([
        "MACRO AVERAGE",
        "",
        "",
        "",
        "",
        "",
        f'=IFERROR(AVERAGE(G2:G{total_row-1}),"")',
        f'=IFERROR(AVERAGE(H2:H{total_row-1}),"")'
    ])

    for cell in summary[1]:
        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True)

    for col in range(1, 9):
        summary.column_dimensions[
            get_column_letter(col)
        ].width = 23

    summary.column_dimensions["B"].width = 32
    summary.freeze_panes = "A2"

    for r in range(2, summary.max_row + 1):
        summary.cell(r, 7).number_format = "0.0%"
        summary.cell(r, 8).number_format = "0.0%"

    for cell in summary[total_row]:
        cell.font = Font(bold=True)

    for cell in summary[macro_row]:
        cell.font = Font(bold=True)


    # --------------------------------------------------
    # 9. SAVE WORKBOOK
    # --------------------------------------------------

    wb.save(OUTPUT_XLSX)

    print("\n================================")
    print("BM25 EVALUATION WORKBOOK CREATED")
    print("================================")
    print("Output:", OUTPUT_XLSX)
    print("Claims:", len(grouped))
    print("Documents:", len(selected))
    print("\nBM25 was NOT rerun.")
    print("Original CSV and database were NOT modified.")


if __name__ == "__main__":
    main()