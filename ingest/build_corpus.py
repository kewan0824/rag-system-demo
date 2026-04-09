import json
from pathlib import Path
from ingest.chunk import chunk_text

def build_jsonl_from_txt_folder(txt_dir: str, out_jsonl: str):
    txt_dir = Path(txt_dir)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_chunks = 0
    with out_path.open("w", encoding="utf-8") as f_out:
        for t in txt_dir.glob("*.txt"):
            text = t.read_text(encoding="utf-8", errors="ignore")
            _, metas = chunk_text(text, source_id=t.stem)
            for m in metas:
                f_out.write(json.dumps(m, ensure_ascii=False) + "\n")
                n_chunks += 1

    return n_chunks
