"""Build the final report DOCX and PDF in the hand-edited interim layout.

The interim report was finished by hand in Word: a navy title band in the
header, a "Page X of Y" footer, tighter margins, and smaller screenshots.
Rather than approximating that look, this script uses the hand-edited interim
DOCX (stored as ``assets/report_reference_final.docx``) as the pandoc reference
document, renames the header/footer to the final title, and scales the final
report figures to the interim screenshot widths. The PDF is then rendered from
the DOCX so both artefacts share one layout.

Usage:
    .venv/bin/python scripts/build_final_report.py
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.shared import Cm

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "FINAL_REPORT_CONCISE.md"
REFERENCE = ROOT / "assets" / "report_reference_final.docx"
DOCX = ROOT / "docs" / "Rajeesh_Vengilatt_MotorWatch_FinalReport.docx"
PDF = ROOT / "docs" / "Rajeesh_Vengilatt_MotorWatch_FinalReport.pdf"

# Figure widths in inches. The content column is 7.46 in (A4, 0.4 in margins);
# widths are kept below that so figures never bleed into the margins. Large
# engine plots are held near 5.6-6.0 in so the report stays compact and the
# learner can trim the page count in Word without the figures dominating.
IMAGE_WIDTHS = [
    5.60,  # Figure 1  class balance
    6.20,  # Figure 2  sensor distributions by condition
    6.20,  # Figure 3  sensor readings by condition
    6.00,  # Figure 4  correlation matrix
    6.00,  # Figure 5  model comparison
    5.80,  # Figure 6  test confusion matrix
    6.00,  # Figure 7  validation versus test
    6.00,  # Figure 8  permutation importance
    5.80,  # Figure 9  ROC curve
    5.80,  # Figure 10 PR curve
    5.80,  # Figure 11 calibration curve
    6.00,  # Figure 12 standardised profile
    4.80,  # Figure 13 folder structure
    4.50,  # Figure 14 Actions run
    5.20,  # Figure 15 Streamlit screenshot
    4.30,  # Figure 16 MLflow run list
    5.60,  # Figure 17 Actions artifacts
]


def _docx_builder():
    """Load the shared markdown-preparation helper."""
    spec = importlib.util.spec_from_file_location(
        "build_report_docx", ROOT / "scripts" / "build_report_docx.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def build_docx(source: Path, destination: Path, reference: Path) -> Path:
    builder = _docx_builder()
    with tempfile.NamedTemporaryFile(
        "w", suffix=".md", dir=ROOT, delete=False, encoding="utf-8"
    ) as handle:
        prepared = Path(handle.name)
    try:
        builder._prepare_markdown(source, prepared)
        subprocess.run(
            [
                "pandoc",
                str(prepared),
                "--from",
                "markdown+pipe_tables+fenced_code_blocks+raw_attribute",
                "--to",
                "docx",
                f"--reference-doc={reference}",
                f"--resource-path={ROOT}",
                "-o",
                str(destination),
            ],
            check=True,
            cwd=ROOT,
        )
    finally:
        prepared.unlink(missing_ok=True)

    document = Document(str(destination))
    document.core_properties.title = "MotorWatch — Final Project Report"
    document.core_properties.author = "Rajeesh Vengilatt"
    document.core_properties.subject = "MotorWatch capstone project report"
    document.core_properties.comments = "Generated from the report markdown source."

    for index, shape in enumerate(document.inline_shapes):
        width = IMAGE_WIDTHS[index] if index < len(IMAGE_WIDTHS) else IMAGE_WIDTHS[-1]
        aspect = shape.height / shape.width if shape.width else 1
        shape.width = Cm(width * 2.54)
        shape.height = Cm(width * 2.54 * aspect)

    # Keep table rows intact and repeat the header row when a table spans pages.
    for table in document.tables:
        for index, row in enumerate(table.rows):
            properties = row._tr.get_or_add_trPr()
            properties.append(OxmlElement("w:cantSplit"))
            if index == 0:
                properties.append(OxmlElement("w:tblHeader"))

        # The workflow table has a narrow first column and a long command
        # column; the default equal widths make it needlessly tall.
        header = [cell.text.strip() for cell in table.rows[0].cells]
        if header[:2] == ["#", "Step"]:
            widths = [Cm(1.0), Cm(5.0), Cm(12.9)]
            table.autofit = False
            table.allow_autofit = False
            for column, width in zip(table.columns, widths, strict=False):
                column.width = width
            for row in table.rows:
                for cell, width in zip(row.cells, widths, strict=False):
                    cell.width = width

    # Keep a figure image with its caption, and a table caption with the
    # table that follows it.
    for paragraph in document.paragraphs:
        if paragraph._p.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing"):
            paragraph.paragraph_format.keep_with_next = True
        if paragraph.text.strip().startswith("Table "):
            following = paragraph._p.getnext()
            if following is not None and following.tag.endswith("}tbl"):
                paragraph.paragraph_format.keep_with_next = True

    document.save(str(destination))
    return destination


def build_pdf(docx: Path, pdf: Path) -> Path:
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                "soffice",
                f"-env:UserInstallation=file://{profile}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(pdf.parent),
                str(docx),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    produced = pdf.parent / f"{docx.stem}.pdf"
    if produced != pdf:
        produced.replace(pdf)
    return pdf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--docx", default=str(DOCX))
    parser.add_argument("--pdf", default=str(PDF))
    parser.add_argument("--reference", default=str(REFERENCE))
    args = parser.parse_args()

    docx = build_docx(
        Path(args.source).resolve(),
        Path(args.docx).resolve(),
        Path(args.reference).resolve(),
    )
    pdf = build_pdf(docx, Path(args.pdf).resolve())
    print(f"DOCX: {docx} ({docx.stat().st_size / 1024:.0f} KB)")
    print(f"PDF : {pdf} ({pdf.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
