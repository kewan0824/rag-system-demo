from pathlib import Path
import fitz  # PyMuPDF

def parse_pdf_to_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    parts = []
    for page in doc:
        parts.append(page.get_text("text"))
    return "\n".join(parts)

def parse_folder(pdf_dir: str, out_dir: str):
    pdf_dir = Path(pdf_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in pdf_dir.glob("*.pdf"):
        text = parse_pdf_to_text(str(p))
        (out_dir / f"{p.stem}.txt").write_text(text, encoding="utf-8")
