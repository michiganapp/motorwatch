"""Render the interim report markdown to a paginated PDF.

Pipeline: markdown → styled HTML → headless Chrome (A4, page-number footer).

Usage:
    .venv/bin/python scripts/build_report_pdf.py
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "INTERIM_REPORT.md"
HTML_PATH = ROOT / "docs" / "INTERIM_REPORT.html"
PDF_PATH = ROOT / "docs" / "Raj_MotorWatch_InterimReport.pdf"

CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
PORT = 9333

CSS = """
@page {
  size: A4;
  margin: 16mm 18mm 18mm 18mm;
}
* { box-sizing: border-box; }
body {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 10.2pt;
  line-height: 1.52;
  color: #1f2937;
  margin: 0;
  -webkit-print-color-adjust: exact;
}
h1, h2, h3, h4 { color: #0f2a44; line-height: 1.25; }
h1 { font-size: 22pt; margin: 0 0 8px; }
h2 {
  font-size: 15pt;
  margin: 22px 0 10px;
  padding-bottom: 5px;
  border-bottom: 2px solid #dbe4ee;
  page-break-after: avoid;
}
h3 { font-size: 12pt; margin: 16px 0 6px; page-break-after: avoid; }
h4 { font-size: 10.8pt; margin: 12px 0 4px; }
p { margin: 0 0 8px; text-align: left; }
ul, ol { margin: 0 0 9px 0; padding-left: 20px; }
li { margin-bottom: 3px; }
strong { color: #0f2a44; }
a { color: #1d4ed8; text-decoration: none; }
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 8.8pt;
  background: #f1f5f9;
  padding: 1px 4px;
  border-radius: 3px;
}
pre {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 5px;
  padding: 8px 10px;
  overflow-wrap: anywhere;
  white-space: pre-wrap;
  page-break-inside: avoid;
}
pre code { background: none; padding: 0; font-size: 7.6pt; line-height: 1.35; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8px 0 12px;
  font-size: 8.9pt;
  page-break-inside: avoid;
}
th {
  background: #0f2a44;
  color: #ffffff;
  text-align: left;
  padding: 6px 7px;
  font-weight: 600;
}
td { border: 1px solid #d7e0ea; padding: 5px 7px; vertical-align: top; }
tr:nth-child(even) td { background: #f6f9fc; }
figure {
  margin: 10px 0 14px;
  page-break-inside: avoid;
  text-align: center;
}
figure img {
  max-width: 100%;
  max-height: 190mm;
  display: block;
  margin: 0 auto 6px;
  border: 1px solid #e2e8f0;
}
img {
  max-width: 100%;
  max-height: 140mm;
  display: block;
  margin: 8px auto 4px;
  border: 1px solid #e2e8f0;
}
figcaption {
  font-size: 8.8pt;
  color: #4b5563;
  text-align: left;
  line-height: 1.4;
}
.page-break { page-break-after: always; height: 0; }
.keep { page-break-inside: avoid; }
.cover {
  min-height: 244mm;
  display: flex;
  flex-direction: column;
  text-align: left;
  border-top: 10px solid #0f2a44;
  padding-top: 20mm;
}
.cover-top h1 { font-size: 40pt; letter-spacing: -0.6px; margin: 0 0 2px; }
.cover-top h2 { border: none; font-size: 19pt; color: #1d4ed8; margin: 0 0 18px; padding: 0; }
.cover-top h3 {
  font-size: 12.5pt;
  font-weight: 500;
  color: #374151;
  max-width: 140mm;
  line-height: 1.45;
  margin: 0;
  border-top: 1px solid #dbe4ee;
  padding-top: 11px;
}
.cover-meta {
  margin-top: 52mm;
  max-width: 168mm;
}
.cover-meta dl {
  display: grid;
  grid-template-columns: 40mm 1fr;
  row-gap: 6px;
  margin: 0;
  align-items: baseline;
}
.cover-meta dt {
  font-size: 10.5pt;
  font-weight: 600;
  color: #0f2a44;
  margin: 0;
}
.cover-meta dd {
  font-size: 10.5pt;
  margin: 0;
  overflow-wrap: anywhere;
}
.cover-meta strong { color: #0f2a44; }
.cover-foot {
  margin-top: auto;
  border-top: 1px solid #dbe4ee;
  padding-top: 7px;
  max-width: 168mm;
}
.cover-foot p {
  font-size: 9.2pt;
  color: #4b5563;
  margin: 0;
  text-align: left;
  line-height: 1.5;
}
.cover-foot strong { color: #374151; }
"""

TITLE = "MotorWatch — Interim Project Report"

FOOTER = """
<div style="width:100%;font-family:Helvetica,Arial,sans-serif;font-size:8px;
color:#6b7280;padding:0 18mm;display:flex;justify-content:space-between;">
  <span>__TITLE__</span>
  <span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>
</div>
"""


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def render_html() -> str:
    text = _read(SOURCE)
    text = text.replace("__CODE_REGISTER__", _read(ROOT / "scripts" / "register_engine_data.py"))
    text = text.replace("__CODE_PREPARE__", _read(ROOT / "scripts" / "prepare_engine_data.py"))
    text = text.replace("__CODE_TUNING__", _read(ROOT / "src" / "engine" / "train.py"))
    text = text.replace("__CODE_PREDICT__", _read(ROOT / "pages" / "1_Predict.py"))
    text = text.replace("__CODE_PIPELINE__", _read(ROOT / ".github" / "workflows" / "pipeline.yml"))

    body = markdown.markdown(
        text,
        extensions=[
            "tables", "fenced_code", "md_in_html", "sane_lists", "attr_list", "def_list"
        ],
    )
    body = _keep_table_captions(body)
    extra_css = ""
    if "CONCISE" in SOURCE.name:
        extra_css = """
body { font-size: 11pt; line-height: 1.65; }
h2 { margin: 26px 0 12px; }
img { max-height: 150mm; }
"""
        # The expanded analysis plus evidence-heavy appendices must fit the
        # brief's page limits (10-15 interim, <=25 final).
        if "interim" in SOURCE.name.lower():
            extra_css += """
body { font-size: 9.4pt; line-height: 1.38; }
h2 { margin: 14px 0 7px; }
h3 { margin: 10px 0 4px; }
p { margin-bottom: 5px; }
li { margin-bottom: 2px; }
table { font-size: 8pt; margin: 5px 0 7px; }
th { padding: 4px 5px; }
td { padding: 3px 5px; }
figcaption { font-size: 8pt; }
img { max-height: 112mm; }
figure { margin: 7px 0 9px; }
"""
        else:
            extra_css += """
body { font-size: 10.5pt; line-height: 1.52; }
h2 { margin: 20px 0 10px; }
img { max-height: 132mm; }
"""
    html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<base href="{ROOT.as_uri()}/">
<title>{TITLE}</title>
<style>{CSS}{extra_css}</style>
</head><body>{body}</body></html>"""
    HTML_PATH.write_text(html, encoding="utf-8")
    return html


def _keep_table_captions(body: str) -> str:
    """Wrap a table caption and its table so Chrome cannot split them."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(body, "html.parser")
    for paragraph in soup.find_all("p"):
        text = paragraph.get_text(" ", strip=True)
        # Only real captions ("Table 4. ...") count; a sentence such as
        # "Table 10 is the central result ..." must not steal the next table.
        if not re.match(r"^Table \d+\.", text):
            continue
        table = paragraph.find_next_sibling("table")
        if table is None:
            continue
        wrapper = soup.new_tag("div")
        wrapper["class"] = "keep"
        paragraph.insert_before(wrapper)
        wrapper.append(paragraph)
        wrapper.append(table)
    return str(soup)


def _ws_send(ws, message_id: int, method: str, params: dict | None = None) -> dict:
    ws.send(json.dumps({"id": message_id, "method": method, "params": params or {}}))
    while True:
        message = json.loads(ws.recv())
        if message.get("id") == message_id:
            if "error" in message:
                raise RuntimeError(message["error"])
            return message.get("result", {})


def print_pdf_cdp() -> bool:
    """Print with Chrome DevTools Protocol so CSS A4 and footer numbers apply."""
    try:
        from websockets.sync.client import connect
    except Exception:
        return False

    profile = tempfile.mkdtemp(prefix="mw-chrome-")
    chrome = subprocess.Popen(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--remote-debugging-port={PORT}",
            f"--user-data-dir={profile}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        endpoint = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/json/version", timeout=1
                ) as response:
                    json.load(response)
                # Open a real page target; the browser endpoint has no Page domain.
                request = urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/json/new?{urllib.parse.quote(HTML_PATH.resolve().as_uri(), safe='')}",
                    method="PUT",
                )
                with urllib.request.urlopen(request, timeout=2) as response:
                    endpoint = json.load(response)["webSocketDebuggerUrl"]
                break
            except Exception:
                time.sleep(0.25)
        if not endpoint:
            return False

        with connect(endpoint, max_size=None) as ws:
            _ws_send(ws, 1, "Page.enable")
            _ws_send(
                ws,
                2,
                "Page.navigate",
                {"url": HTML_PATH.resolve().as_uri()},
            )
            # Poll readiness so the print call sees fonts and images.
            for _ in range(80):
                state = _ws_send(
                    ws,
                    21,
                    "Runtime.evaluate",
                    {"expression": "document.readyState", "returnByValue": True},
                )
                if state.get("result", {}).get("value") == "complete":
                    break
                time.sleep(0.25)
            time.sleep(1.0)
            _ws_send(
                ws,
                3,
                "Runtime.evaluate",
                {"expression": "document.fonts.ready.then(() => true)", "awaitPromise": True},
            )
            result = _ws_send(
                ws,
                4,
                "Page.printToPDF",
                {
                    "printBackground": True,
                    "preferCSSPageSize": True,
                    "displayHeaderFooter": True,
                    "headerTemplate": "<div></div>",
                    "footerTemplate": FOOTER.replace("__TITLE__", TITLE),
                    "marginTop": 0.63,
                    "marginBottom": 0.71,
                    "marginLeft": 0.71,
                    "marginRight": 0.71,
                },
            )
            PDF_PATH.write_bytes(base64.b64decode(result["data"]))
            return True
    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=10)
        except subprocess.TimeoutExpired:
            chrome.kill()


def print_pdf_plain() -> None:
    """Fallback: plain Chrome print, then stamp page numbers with pypdf."""
    subprocess.run(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            HTML_PATH.resolve().as_uri(),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _stamp_page_numbers(PDF_PATH)


def _stamp_page_numbers(path: Path) -> None:
    from io import BytesIO

    from pypdf import PdfReader, PdfWriter
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    reader = PdfReader(str(path))
    writer = PdfWriter()
    total = len(reader.pages)
    for index, page in enumerate(reader.pages, start=1):
        buffer = BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)
        c.setFont("Helvetica", 8)
        c.setFillColorRGB(0.42, 0.45, 0.5)
        c.drawString(51, 22, TITLE)
        c.drawRightString(A4[0] - 51, 22, f"Page {index} of {total}")
        c.save()
        buffer.seek(0)
        overlay = PdfReader(buffer).pages[0]
        page.merge_page(overlay)
        writer.add_page(page)
    with path.open("wb") as handle:
        writer.write(handle)


def main() -> int:
    global SOURCE, HTML_PATH, PDF_PATH, TITLE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(SOURCE), help="Markdown source file")
    parser.add_argument("--pdf", default=str(PDF_PATH), help="Output PDF path")
    args = parser.parse_args()

    SOURCE = Path(args.source).resolve()
    PDF_PATH = Path(args.pdf).resolve()
    HTML_PATH = PDF_PATH.with_suffix(".html")
    TITLE = (
        "MotorWatch — Final Project Report"
        if "Final" in PDF_PATH.name
        else "MotorWatch — Interim Project Report"
    )

    render_html()
    print(f"HTML: {HTML_PATH.relative_to(ROOT)}")
    ok = print_pdf_cdp()
    if not ok:
        print("CDP print unavailable; using Chrome + page-number stamping.")
        print_pdf_plain()
    print(f"PDF : {PDF_PATH.relative_to(ROOT)} ({PDF_PATH.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
