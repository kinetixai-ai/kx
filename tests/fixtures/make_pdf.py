"""A small multi-page PDF with real text (headings, a figure, references), with no dependencies.

Used by the tests and by the CI smoke test of the standalone binary:
    python tests/fixtures/make_pdf.py OUT.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path


def make_paper(path, pages: list[list[str]]) -> bytes:
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    out_objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    n = 4
    kids = []
    for lines in pages:
        body = "BT /F1 11 Tf 72 740 Td 14 TL " + " ".join(f"({esc(l)}) Tj T*" for l in lines) + " ET"
        stream = body.encode("latin-1")
        kids.append(n)
        out_objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {n + 1} 0 R "
                        f"/Resources << /Font << /F1 3 0 R >> >> >>".encode())
        out_objs.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        n += 2
    out_objs[1] = (f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>").encode()
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(out_objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(out_objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(out_objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)
    return out


PAGES = [
    ["A Tiny Study of Sparse Retrieval", "Abstract", "We study sparse retrieval with BM25 on small corpora.",
     "1 Introduction", "Retrieval matters for question answering."],
    ["2 Method", "2.1 Indexing", "We index passages of 120 words with BM25 weights.",
     "2.2 Ranking", "Documents are ranked by score and the top five are kept.",
     "Figure 1: Recall at five on the dev set."],
    ["3 Results", "Recall at five reaches 0.71 on the dev set.", "4 Conclusion",
     "Sparse retrieval is a strong baseline.", "References",
     "[1] S. Robertson. The probabilistic relevance framework. arXiv:0904.1234, 2009.",
     "[2] V. Karpukhin. Dense passage retrieval. doi:10.18653/v1/2020.emnlp-main.550"],
]



if __name__ == "__main__":
    make_paper(Path(sys.argv[1]), PAGES)
