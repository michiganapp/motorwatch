"""Restyle a generated report DOCX to match a hand-edited reference DOCX.

The final report is generated from markdown with pandoc. The interim report was
then edited by hand in Word: narrower margins, a title header, a footer with the
"Page X of Y" fields, and smaller screenshots. This script copies those visible
choices onto the freshly generated final DOCX without touching the reference
file itself.

Usage:
    .venv/bin/python scripts/restyle_docx_like.py \
        --docx docs/Rajeesh_Vengilatt_MotorWatch_FinalReport.docx \
        --like  "/path/to/Rajeesh_Vengilatt_MotorWatch_InterimReport-v2.docx" \
        --label "Final Project Report"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

# Widths, in inches, copied from the hand-edited interim DOCX. The final report
# has three extra figures; they take the nearest interim size so the page stays
# consistent with the interim layout.
FINAL_IMAGE_WIDTHS = [
    2.74,  # Figure 1  class balance
    5.69,  # Figure 2  sensor readings by condition
    2.02,  # Figure 3  correlation matrix
    3.12,  # Figure 4  model comparison
    2.13,  # Figure 5  test confusion matrix
    4.45,  # Figure 6  validation versus test
    3.32,  # Figure 7  permutation importance
    3.20,  # Figure 8  ROC curve
    2.13,  # Figure 9  calibration curve
    4.45,  # Figure 10 standardised profile
    3.53,  # Figure 11 folder structure
    3.82,  # Figure 12 Actions run
    4.60,  # Figure 13 Streamlit screenshot
]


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


def _set_header(section, label: str) -> None:
    header = section.header
    header.is_linked_to_previous = False
    paragraph = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
    paragraph.text = ""
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(f"MotorWatch — {label}")
    run.bold = True
    run.font.size = Pt(14)
    run.font.name = "Calibri"
    run.font.color.rgb = RGBColor(0x0F, 0x2A, 0x44)


def _set_footer(section, label: str) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    paragraph.text = ""
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    prefix = f"MOTORWATCH — {label}  - Rajeesh Vengilatt|  Page "
    run = paragraph.add_run(prefix)
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
    _add_field(paragraph, "PAGE")
    middle = paragraph.add_run(" of ")
    middle.font.size = Pt(8)
    middle.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)
    _add_field(paragraph, "NUMPAGES")


def restyle(docx: Path, like: Path, label: str) -> None:
    reference = Document(str(like))
    document = Document(str(docx))

    source = reference.sections[0]
    for section in document.sections:
        section.page_width = source.page_width
        section.page_height = source.page_height
        section.top_margin = source.top_margin
        section.bottom_margin = source.bottom_margin
        section.left_margin = source.left_margin
        section.right_margin = source.right_margin
        section.header_distance = source.header_distance
        section.footer_distance = source.footer_distance
        _set_header(section, label)
        _set_footer(section, label)

    document.core_properties.title = f"MotorWatch — {label}"
    document.core_properties.author = "Rajeesh Vengilatt"

    shapes = list(document.inline_shapes)
    for index, shape in enumerate(shapes):
        target_width = FINAL_IMAGE_WIDTHS[index] if index < len(FINAL_IMAGE_WIDTHS) else 4.45
        aspect = shape.height / shape.width if shape.width else 1
        shape.width = Cm(target_width * 2.54)
        shape.height = Cm(target_width * 2.54 * aspect)

    document.save(str(docx))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docx", required=True, help="DOCX to restyle in place")
    parser.add_argument("--like", required=True, help="Hand-edited reference DOCX")
    parser.add_argument("--label", default="Final Project Report")
    args = parser.parse_args()

    restyle(Path(args.docx).resolve(), Path(args.like).resolve(), args.label)
    print(f"Restyled {args.docx} like {Path(args.like).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
