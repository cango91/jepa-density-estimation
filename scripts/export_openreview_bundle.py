#!/usr/bin/env python3
"""Export double-blind OpenReview LaTeX source and code/data supplementary archives."""

from __future__ import annotations

import re
import shutil
import subprocess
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


def assert_clean_blind_text(text: str, context: str) -> None:
    for token in FORBIDDEN_BLIND_TOKENS:
        if token.lower() in text.lower():
            raise RuntimeError(f"Residual identifying token {token!r} found in {context}")


def strip_for_blind_review(tex: str) -> str:
    """Anonymize `\\author{...}`, disable `\\iclrfinalcopy`, and keep anonymous `\\ificlrfinal` branches."""
    blind_tex, n_sub = re.subn(
        r"\\author\{.*?\n\}\n",
        r"\\author{Anonymous Authors}\n",
        tex,
        count=1,
        flags=re.DOTALL,
    )
    if n_sub != 1:
        raise RuntimeError("Could not locate \\author{...} block in paper/main.tex")

    blind_tex = re.sub(
        r"^[ \t]*\\iclrfinalcopy\b",
        r"% \\iclrfinalcopy",
        blind_tex,
        flags=re.MULTILINE,
    )

    blind_tex = re.sub(
        r"\\ificlrfinal\b(.*?)(?:\\else\b(.*?))?\\fi\b",
        lambda m: (m.group(2) or "").strip(),
        blind_tex,
        flags=re.DOTALL,
    )

    if re.search(r"^\s*\\iclrfinalcopy\b", blind_tex, flags=re.MULTILINE):
        raise RuntimeError("\\iclrfinalcopy must remain commented out for double-blind submission")

    assert_clean_blind_text(blind_tex, "blind main.tex")
    return blind_tex


def _scrub_readme(readme: str) -> str:
    cleaned = re.sub(r"https?://github\.com/[^\s)\]]+", "[anonymous-repository]", readme)
    assert_clean_blind_text(cleaned, "blind README.md")
    return cleaned


def _scrub_license(lic: str) -> str:
    cleaned = re.sub(r"Copyright \(c\) \d{4} .*", "Copyright (c) 2026 Anonymous Authors", lic)
    assert_clean_blind_text(cleaned, "blind LICENSE")
    return cleaned


def _scrub_self_script(src: str) -> str:
    cleaned = re.sub(
        r"FORBIDDEN_BLIND_TOKENS\s*=\s*\(.*?\)",
        'FORBIDDEN_BLIND_TOKENS = ("REDACTED_IN_BLIND_ARCHIVE",)',
        src,
        count=1,
        flags=re.DOTALL,
    )
    assert_clean_blind_text(cleaned, "blind scripts/export_openreview_bundle.py")
    return cleaned


def _audit_zip(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            assert_clean_blind_text(info.filename, f"archive path {info.filename}")
            if info.filename.endswith((".pdf", ".png", ".jpg")):
                continue
            raw = zf.read(info.filename).decode("utf-8", errors="ignore")
            assert_clean_blind_text(raw, f"{zip_path.name}:{info.filename}")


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
    _audit_zip(out_zip)
    print(f"Exported double-blind OpenReview LaTeX archive: {out_zip} ({out_zip.stat().st_size // 1024} KB)")


def export_blind_supplementary_zip(out_zip: Path, blind_pdf: Path | None = None) -> None:
    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    blind_tex = strip_for_blind_review(tex)
    pdf_candidate = blind_pdf if blind_pdf is not None else (PAPER_DIR / "review.pdf")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.md", _scrub_readme((REPO_ROOT / "README.md").read_text(encoding="utf-8")))
        zf.writestr("LICENSE", _scrub_license((REPO_ROOT / "LICENSE").read_text(encoding="utf-8")))
        for top_file in ("pyproject.toml", "uv.lock"):
            zf.write(REPO_ROOT / top_file, arcname=top_file)
        for folder in ("src", "tests", "results"):
            for p in sorted((REPO_ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
                    zf.write(p, arcname=p.relative_to(REPO_ROOT).as_posix())
        if (REPO_ROOT / "lean").exists():
            for p in sorted((REPO_ROOT / "lean").rglob("*")):
                if p.is_file() and ".lake" not in p.parts and not p.name.startswith("."):
                    zf.write(p, arcname=p.relative_to(REPO_ROOT).as_posix())
        for p in sorted((REPO_ROOT / "scripts").glob("*.py")):
            rel = p.relative_to(REPO_ROOT).as_posix()
            if p.name == "export_openreview_bundle.py":
                zf.writestr(rel, _scrub_self_script(p.read_text(encoding="utf-8")))
            else:
                zf.write(p, arcname=rel)
        zf.writestr("paper/main.tex", blind_tex)
        for fname in ("math_commands.tex", "iclr2027_conference.sty", "iclr2027_conference.bst", "references.bib"):
            zf.write(PAPER_DIR / fname, arcname=f"paper/{fname}")
        for fig in sorted((PAPER_DIR / "figures").glob("*.pdf")):
            zf.write(fig, arcname=f"paper/figures/{fig.name}")
        if pdf_candidate.exists():
            if shutil.which("pdftotext"):
                pdf_txt = subprocess.check_output(["pdftotext", str(pdf_candidate), "-"], text=True)
                assert_clean_blind_text(pdf_txt, f"blind PDF {pdf_candidate.name}")
            zf.write(pdf_candidate, arcname="paper/main.pdf")
    _audit_zip(out_zip)
    print(f"Exported double-blind supplementary archive: {out_zip} ({out_zip.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    export_blind_zip(PAPER_DIR / "iclr2027_anonymous_source.zip")
    export_blind_supplementary_zip(PAPER_DIR / "iclr2027_anonymous_supplementary.zip")
