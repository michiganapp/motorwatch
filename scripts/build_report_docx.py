"""Build an editable Word version of a report from its markdown source.

The PDF is the submission artefact. This script exists so the report can be
edited in Word when the cover or wording needs a last-minute change.

Pipeline: markdown → (image/code substitution) → pandoc → .docx, styled with
`assets/report_reference.docx` and finished with page numbers in the footer.

Usage:
    .venv/bin/python scripts/build_report_docx.py \
        --source docs/INTERIM_REPORT_CONCISE.md \
        --docx docs/Rajeesh_Vengilatt_MotorWatch_InterimReport.docx
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "assets" / "report_reference.docx"

SUBSTITUTIONS = {
    "__CODE_REGISTER__": ROOT / "scripts" / "register_engine_data.py",
    "__CODE_PREPARE__": ROOT / "scripts" / "prepare_engine_data.py",
    "__CODE_TUNING__": ROOT / "src" / "engine" / "train.py",
    "__CODE_PREDICT__": ROOT / "pages" / "1_Predict.py",
    "__CODE_PIPELINE__": ROOT / ".github" / "workflows" / "pipeline.yml",
}

# Pandoc drops raw HTML, so page breaks are expressed as raw OpenXML instead.
PAGE_BREAK = (
    '```{=openxml}\n'
    '<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n'
    '```'
)


def _prepare_markdown(source: Path, destination: Path) -> None:
    text = source.read_text(encoding="utf-8")
    for marker, path in SUBSTITUTIONS.items():
        text = text.replace(marker, path.read_text(encoding="utf-8"))
    text = text.replace('<div class="page-break"></div>', PAGE_BREAK)
    destination.write_text(text, encoding="utf-8")


def ensure_reference_doc(force: bool = False) -> Path:
    """Create a styled pandoc reference document once and reuse it."""
    if REFERENCE.exists() and not force:
        return REFERENCE
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    default = subprocess.run(
        ["pandoc", "--print-default-data-file", "reference.docx"],
        check=True,
        capture_output=True,
    ).stdout
    REFERENCE.write_bytes(default)

    document = Document(str(REFERENCE))
    styles = document.styles

    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.35

    headings = {
        "Heading 1": (22, 0x0F, 0x2A, 0x44),
        "Heading 2": (14.5, 0x0F, 0x2A, 0x44),
        "Heading 3": (12, 0x0F, 0x2A, 0x44),
        "Heading 4": (11, 0x37, 0x41, 0x51),
    }
    for name, (size, red, green, blue) in headings.items():
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(red, green, blue)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.keep_with_next = True

    # The cover uses Heading 1/2/3; give it room above so it does not sit on
    # the top margin in Word.
    styles["Heading 1"].paragraph_format.space_before = Pt(64)
    styles["Heading 2"].paragraph_format.space_before = Pt(10)
    styles["Heading 3"].paragraph_format.space_before = Pt(10)

    for name in ("Definition Term", "Definition"):
        style = next((s for s in styles if s.name == name), None)
        if style is not None:
            style.paragraph_format.space_before = Pt(10)
            style.paragraph_format.space_after = Pt(2)

    for name in ("Source Code", "Verbatim Char"):
        style = next((s for s in styles if s.name == name), None)
        if style is not None:
            style.font.name = "Consolas"
            style.font.size = Pt(8.5)

    caption = next((s for s in styles if s.name == "Caption"), None)
    if caption is not None:
        caption.font.size = Pt(9)
        caption.font.italic = False
        caption.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)

    for section in document.sections:
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2)
        section.right_margin = Cm(2)

    document.save(str(REFERENCE))
    return REFERENCE


def _add_field(paragraph, instruction: str) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)


def finalise(path: Path, title: str) -> None:
    """Add core properties, A4 layout and a 'Page X of Y' footer."""
    document = Document(str(path))

    document.core_properties.title = title
    document.core_properties.author = "Rajeesh Vengilatt"
    document.core_properties.subject = "MotorWatch capstone project report"
    document.core_properties.comments = "Generated from the report markdown source."

    for section in document.sections:
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2)
        section.right_margin = Cm(2)

        footer = section.footer
        paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        paragraph.text = ""
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = paragraph.add_run(f"{title}  |  Page ")
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
        _add_field(paragraph, "PAGE")
        middle = paragraph.add_run(" of ")
        middle.font.size = Pt(8)
        middle.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
        _add_field(paragraph, "NUMPAGES")

    document.save(str(path))


def build(source: Path, destination: Path, title: str, force: bool = False) -> Path:
    reference = ensure_reference_doc(force)
    with tempfile.NamedTemporaryFile(
        "w", suffix=".md", dir=ROOT, delete=False, encoding="utf-8"
    ) as handle:
        temporary = Path(handle.name)
    try:
        _prepare_markdown(source, temporary)
        subprocess.run(
            [
                "pandoc",
                str(temporary),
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
        temporary.unlink(missing_ok=True)

    finalise(destination, title)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Markdown source file")
    parser.add_argument("--docx", required=True, help="Output .docx path")
    parser.add_argument(
        "--refresh-reference",
        action="store_true",
        help="Rebuild assets/report_reference.docx before converting",
    )
    args = parser.parse_args()

    source = Path(args.source).resolve()
    destination = Path(args.docx).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    title = (
        "MotorWatch — Final Project Report"
        if "Final" in destination.name
        else "MotorWatch — Interim Project Report"
    )

    build(source, destination, title, force=args.refresh_reference)
    print(f"DOCX: {destination} ({destination.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
