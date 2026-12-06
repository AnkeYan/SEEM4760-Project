"""Create the presentation Q&A handout PDF from its editable Markdown source."""
from pathlib import Path

import build_handoff_pdf as renderer

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    renderer.FONT = Path(r"C:\Windows\Fonts\msyh.ttc")
    renderer.main(source=ROOT / "docs" / "PRESENTATION_QA_zh-TW.md",
                  target=ROOT / "output" / "pdf" / "SEEM4760_Presentation_QA_zh-TW.pdf",
                  title="SEEM4760 HDP-HMM 匯報 Q&A 速查",
                  header="SEEM4760  |  PRESENTATION Q&A", body_font_size=10,
                  high_contrast=True)
