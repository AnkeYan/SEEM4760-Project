"""Create the presentation Q&A handout PDF from its editable Markdown source."""
from pathlib import Path

from build_handoff_pdf import main

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    main(source=ROOT / "docs" / "PRESENTATION_QA_zh-TW.md",
         target=ROOT / "output" / "pdf" / "SEEM4760_Presentation_QA_zh-TW.pdf",
         title="SEEM4760 HDP-HMM 匯報 Q&A 速查",
         header="SEEM4760  |  PRESENTATION Q&A", body_font_size=8.5)
