#!/usr/bin/env python3
"""Export a double-blind OpenReview LaTeX source archive stripped of author and repository identifiers."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"

FORBIDDEN_BLIND_TOKENS = (
    "Celik",
    "Çelik",
    "keremsoff",
    "Gologlu",
    "Göloğlu",
    "göloğlu",
    "xn--glolu",
    "cango91",
    "github.com/cango91",
)


def strip_for_blind_review(tex: str) -> str:
    """Replace `\\author{...}` and collapse `\\ificlrfinal...\\else...\\fi` blocks to their anonymous branch."""
    blind_tex, n_sub = re.subn(
        r"\\author\{.*?\n\}\n",
        r"\\author{Anonymous Authors}\n",
        tex,
        count=1,
        flags=re.DOTALL,
    )
    if n_sub != 1:
        raise RuntimeError("Could not locate \\author{...} block in paper/main.tex")

    # Collapse \ificlrfinal ... \else ... \fi blocks to the anonymous branch.
    blind_tex = re.sub(
        r"\\ificlrfinal\b(.*?)(?:\\else\b(.*?))?\\fi\b",
        lambda m: (m.group(2) or "").strip(),
        blind_tex,
        flags=re.DOTALL,
    )

    if re.search(r"^\s*\\iclrfinalcopy\b", blind_tex, flags=re.MULTILINE):
        raise RuntimeError("\\iclrfinalcopy must remain commented out for double-blind submission")

    for token in FORBIDDEN_BLIND_TOKENS:
        if token.lower() in blind_tex.lower():
            raise RuntimeError(f"Residual identifying token {token!r} found in blind main.tex")
    return blind_tex


def export_blind_zip(out_zip: Path) -> None:
    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    blind_tex = strip_for_blind_review(tex)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", blind_tex)
        for fname in ("math_commands.tex", "iclr2027_conference.sty", "iclr2027_conference.bst", "references.bib"):
            zf.write(PAPER_DIR / fname, arcname=fname)
        for fig in sorted((PAPER_DIR / "figures").glob("*.pdf")):
            zf.write(fig, arcname=f"figures/{fig.name}")
    print(f"Exported double-blind OpenReview LaTeX archive: {out_zip} ({out_zip.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    export_blind_zip(PAPER_DIR / "iclr2027_anonymous_source.zip")
