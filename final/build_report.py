"""Build final/Burkart_CECS385_FinalReport.pdf from final/report.md.

Usage: uv run python -W ignore final/build_report.py
Makes a light-background copy of the recall chart for print, converts the
markdown to HTML (python-markdown), and prints it to PDF with headless Chrome.
"""

import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
FINAL = ROOT / "final"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: Letter; margin: 0.75in 0.8in 0.75in 0.8in; }
body { font-family: "Times New Roman", Times, serif; font-size: 11pt; line-height: 1.2;
       color: #111; }
h1.title { font-size: 20pt; text-align: center; margin: 2.2in 0 0.4in; line-height: 1.25; }
.title-page { page-break-after: always; text-align: center; }
.author { font-size: 14pt; margin-top: 0.3in; }
.meta { font-size: 12pt; line-height: 1.6; margin-top: 0.3in; }
h2 { font-size: 12.5pt; margin: 10pt 0 3pt; page-break-after: avoid; }
p { margin: 0 0 5pt; text-align: justify; }
ul, ol { margin: 0 0 7pt; padding-left: 22pt; }
li { margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; font-size: 9.5pt; margin: 2pt 0 10pt;
        page-break-inside: avoid; }
th, td { border-top: 0.6pt solid #999; border-bottom: 0.6pt solid #999; padding: 3pt 5pt;
         text-align: left; vertical-align: top; }
th { background: #f0f0f0; }
p.cap { font-size: 9.5pt; font-weight: bold; margin: 8pt 0 2pt; text-align: left;
        page-break-after: avoid; }
figure { margin: 6pt 0 10pt; page-break-inside: avoid; }
figure img { width: 82%; display: block; margin: 0 auto; }
figcaption { font-size: 9.5pt; margin-top: 3pt; }
figcaption::first-line { font-weight: normal; }
pre { font-size: 8.5pt; background: #f6f6f6; padding: 6pt; border: 0.5pt solid #ddd;
      white-space: pre-wrap; page-break-inside: avoid; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.5pt; }
.appendix { page-break-before: always; }
h2#references { page-break-before: always; }
"""


def light_recall_chart():
    import analyze
    import pandas as pd
    analyze.SURFACE, analyze.INK, analyze.INK2, analyze.GRID = "white", "#1a1a1a", "#555555", "#dddddd"
    df = pd.read_csv(ROOT / "results" / "retrieval_heldout.csv")
    analyze.chart(df, ROOT / "figures" / "recall_3x3_light.png",
                  "Evidence recall by chunker and embedder (741 held-out questions)")


def main():
    light_recall_chart()
    md = (FINAL / "report.md").read_text()
    left = [t for t in ("[[",) if t in md]
    if left:
        print("WARNING: unfilled placeholders remain")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "md_in_html", "toc"])
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>Burkart CECS 385 Final Report</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")
    out_html = FINAL / "report.html"
    out_html.write_text(html)
    out_pdf = FINAL / "Burkart_CECS385_FinalReport.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={out_pdf}",
                    out_html.as_uri()], check=True, capture_output=True)
    print(out_pdf)


if __name__ == "__main__":
    main()
