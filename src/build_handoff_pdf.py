"""Render project Markdown guides as shareable PDFs."""
from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, KeepTogether, PageTemplate, Paragraph,
    Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "TEAM_HANDOFF_zh-TW.md"
TARGET = ROOT / "output" / "pdf" / "HDP-HMM_團隊交接與匯報指引.pdf"
FONT = Path(r"C:\Windows\Fonts\NotoSansTC-VF.ttf")
HEADER = "SEEM4760  |  HDP-HMM 專題交接"
INK = "#263746"
ACCENT = "#24547a"


def inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", lambda match: f"<font color='{ACCENT}'>{match.group(1)}</font>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return text


def page_frame(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(colors.HexColor("#d7dce2"))
    canvas.line(38, h - 39, w - 38, h - 39)
    canvas.setFont("NotoTC", 9 if INK == "#000000" else 8)
    canvas.setFillColor(colors.HexColor(INK if INK == "#000000" else "#607080"))
    canvas.drawString(40, h - 32, HEADER)
    canvas.drawRightString(w - 40, 25, f"{doc.page}")
    canvas.restoreState()


def parse_table(lines, styles, available_width):
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        rows.append(cells)
    n = max(len(row) for row in rows)
    weights = []
    for col in range(n):
        lengths = [len(re.sub(r"\*|`", "", row[col])) if col < len(row) else 0 for row in rows]
        weights.append(max(9, min(32, max(lengths))))
    total = sum(weights)
    widths = [available_width * x / total for x in weights]
    cells = []
    for row in rows:
        cells.append([Paragraph(inline(row[col] if col < len(row) else ""),
                                styles["table_head"] if len(cells) == 0 else styles["table"])
                      for col in range(n)])
    table = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1,
                  splitByRow=1, spaceBefore=5, spaceAfter=8)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eff5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fb")]),
        ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#d2dbe3")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def main(source=SOURCE, target=TARGET, title="HDP-HMM 團隊交接與匯報指引",
         header="SEEM4760  |  HDP-HMM 專題交接", body_font_size=8.4,
         high_contrast=False):
    global HEADER, INK, ACCENT
    HEADER = header
    INK = "#000000" if high_contrast else "#263746"
    ACCENT = "#000000" if high_contrast else "#24547a"
    heading = colors.black if high_contrast else colors.HexColor("#173c5a")
    subheading = colors.black if high_contrast else colors.HexColor("#265a79")
    body_color = colors.black if high_contrast else colors.HexColor("#263746")
    pdfmetrics.registerFont(TTFont("NotoTC", str(FONT)))
    pdfmetrics.registerFontFamily("NotoTC", normal="NotoTC", bold="NotoTC", italic="NotoTC")
    styles = {
        "title": ParagraphStyle("title", fontName="NotoTC", fontSize=19 if high_contrast else 17,
                                leading=28 if high_contrast else 24,
                                textColor=heading, spaceAfter=14),
        "h2": ParagraphStyle("h2", fontName="NotoTC", fontSize=15 if high_contrast else 12.2,
                             leading=22 if high_contrast else 18,
                             textColor=heading, spaceBefore=11,
                             spaceAfter=6, keepWithNext=True),
        "h3": ParagraphStyle("h3", fontName="NotoTC", fontSize=12 if high_contrast else 10,
                             leading=18 if high_contrast else 15,
                             textColor=subheading, spaceBefore=7,
                             spaceAfter=4, keepWithNext=True),
        "body": ParagraphStyle("body", fontName="NotoTC", fontSize=body_font_size,
                               leading=body_font_size * 1.55,
                               textColor=body_color, spaceAfter=6 if high_contrast else 4.5),
        "bullet": ParagraphStyle("bullet", fontName="NotoTC", fontSize=body_font_size - 0.1,
                                 leading=(body_font_size - 0.1) * 1.52,
                                 leftIndent=12, firstLineIndent=-10,
                                 textColor=body_color, spaceAfter=5 if high_contrast else 3.5),
        "table": ParagraphStyle("table", fontName="NotoTC", fontSize=7.2, leading=10.8,
                                textColor=body_color),
        "table_head": ParagraphStyle("table_head", fontName="NotoTC", fontSize=7.3,
                                     leading=11, textColor=heading),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(target), pagesize=A4, leftMargin=38, rightMargin=38,
                          topMargin=49, bottomMargin=40, title=title,
                          author="SEEM4760 project team")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id="main", frames=[frame], onPage=page_frame))
    story = []
    lines = source.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("|"):
            batch = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                batch.append(lines[i])
                i += 1
            story.append(parse_table(batch, styles, doc.width))
            continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), styles["title"]))
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), styles["h2"]))
        elif line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), styles["h3"]))
        elif line.startswith("- "):
            story.append(Paragraph("• " + inline(line[2:]), styles["bullet"]))
        elif re.match(r"\d+\. ", line):
            story.append(Paragraph(inline(line), styles["bullet"]))
        else:
            story.append(Paragraph(inline(line), styles["body"]))
        i += 1
    doc.build(story)
    print(target)


if __name__ == "__main__":
    main()
