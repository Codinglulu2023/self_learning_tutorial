"""Export the tutorial notebook to an anonymous, readable code PDF."""

from pathlib import Path
import re

import nbformat
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer


PROJECT_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT_DIR / "notebooks" / "nonhome_discharge_tutorial.ipynb"
OUTPUT = PROJECT_DIR / "output" / "pdf" / "nonhome_discharge_tutorial.pdf"


def escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(0.65 * inch, 0.4 * inch, "Anonymous self-learning tutorial")
    canvas.drawRightString(7.85 * inch, 0.4 * inch, f"Page {doc.page}")
    canvas.restoreState()


def markdown_flowables(source: str, styles) -> list:
    result = []
    for block in re.split(r"\n\s*\n", source.strip()):
        lines = block.splitlines()
        first = lines[0].strip()
        if first.startswith("# "):
            result.append(Paragraph(escape(first[2:]), styles["Title"])); continue
        if first.startswith("## "):
            result.append(Spacer(1, 7)); result.append(Paragraph(escape(first[3:]), styles["Heading2"])); continue
        if first.startswith("### "):
            result.append(Paragraph(escape(first[4:]), styles["Heading3"])); continue
        if all(line.lstrip().startswith(("- ", "1. ", "2. ", "3. ", "4. ", "5. ", "6. ", "7. ", "8. ")) for line in lines if line.strip()):
            for line in lines:
                item = re.sub(r"^\s*(?:-|\d+\.)\s+", "", line)
                result.append(Paragraph("• " + escape(item), styles["Bullet"]));
            continue
        text = " ".join(line.strip() for line in lines)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))
        text = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", text)
        if text.startswith("&gt; "):
            result.append(Paragraph(text[5:], styles["Quote"]))
        else:
            result.append(Paragraph(text, styles["BodyText"]))
    return result


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CodeBlock", fontName="Courier", fontSize=6.8,
                              leading=8.4, leftIndent=8, rightIndent=8,
                              backColor=colors.HexColor("#F3F4F6"),
                              borderColor=colors.HexColor("#3D8DFF"), borderWidth=0.7,
                              borderPadding=6, spaceBefore=4, spaceAfter=6))
    styles.add(ParagraphStyle(name="Quote", parent=styles["BodyText"], leftIndent=12,
                              borderColor=colors.HexColor("#3D8DFF"), borderWidth=1,
                              borderPadding=6, backColor=colors.HexColor("#F7FAFF")))
    styles["Title"].fontName = "Helvetica-Bold"
    styles["Title"].fontSize = 23
    styles["Title"].leading = 27
    styles["Title"].alignment = TA_CENTER
    styles["Heading2"].fontSize = 15
    styles["Heading2"].leading = 18
    styles["Heading2"].textColor = colors.HexColor("#174A73")
    styles["BodyText"].fontSize = 9.2
    styles["BodyText"].leading = 12.5
    styles["Bullet"].fontSize = 9
    styles["Bullet"].leading = 12
    styles["Bullet"].leftIndent = 14

    story = []
    code_number = 0
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            story.extend(markdown_flowables(cell.source, styles))
        elif cell.cell_type == "code":
            code_number += 1
            story.append(Paragraph(f"Code cell {code_number}", styles["Heading3"]))
            lines = cell.source.splitlines() or [""]
            for start in range(0, len(lines), 32):
                story.append(Preformatted("\n".join(lines[start:start + 32]), styles["CodeBlock"]))
            # Include compact text outputs but never patient-level table displays.
            text_outputs = []
            for output in cell.get("outputs", []):
                if output.get("output_type") == "stream":
                    text_outputs.append(output.get("text", ""))
                elif "text/plain" in output.get("data", {}):
                    text_outputs.append(output["data"]["text/plain"])
            if text_outputs:
                combined = "\n".join(text_outputs)
                preview = "\n".join(combined.splitlines()[:24])
                story.append(Paragraph("Selected aggregate output", styles["Heading3"]))
                story.append(Preformatted(preview, styles["CodeBlock"]))
        story.append(Spacer(1, 5))

    story.append(Spacer(1, 14))
    story.append(Paragraph("End of anonymous tutorial", styles["Heading2"]))
    story.append(Paragraph(
        "No MIMIC patient-level data are included in this PDF. Reproduction requires independent credentialed access.",
        styles["BodyText"],
    ))
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=letter, rightMargin=0.6 * inch, leftMargin=0.6 * inch,
        topMargin=0.55 * inch, bottomMargin=0.65 * inch,
        title="Predicting Non-Home Discharge Using Early Hospital Data",
        author="Anonymous",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
