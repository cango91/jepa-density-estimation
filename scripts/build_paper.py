#!/usr/bin/env python3
"""Compile preprint (`paper/main.pdf` by default) and optional double-blind builds."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from export_openreview_bundle import (
    FORBIDDEN_BLIND_TOKENS,
    export_blind_supplementary_zip,
    export_blind_zip,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"


def compile_in_dir(work_dir: Path) -> str:
    for cmd in (
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["bibtex", "main"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
    ):
        proc = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Command {' '.join(cmd)} failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    return (work_dir / "main.log").read_text(encoding="utf-8", errors="replace")


def check_tex_hygiene(tex: str) -> None:
    # Reject Markdown inline-code spans (`foo`) while allowing TeX quotes (`foo' or ``foo'').
    for lineno, line in enumerate(tex.splitlines(), start=1):
        stripped = line.split("%", 1)[0]
        m = re.search(r"(?<!`)`([^`'\n]+)`(?!')", stripped)
        if m:
            raise RuntimeError(f"Markdown backtick span `{m.group(1)}` in paper/main.tex:{lineno}; use \\texttt{{...}}")


def check_log_clean(log_text: str, label: str) -> None:
    bad = [
        line
        for line in log_text.splitlines()
        if re.search(r"(^!|LaTeX Warning|Package .* Warning|Overfull \\hbox|Underfull \\hbox)", line)
    ]
    if bad:
        raise RuntimeError(f"{label} build produced LaTeX warnings/hbox issues:\n" + "\n".join(bad[:25]))


def build_pdf(preprint: bool, out_pdf: Path) -> None:
    tex_orig = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    check_tex_hygiene(tex_orig)

    with tempfile.TemporaryDirectory(prefix="jepa_paper_") as tmp:
        tmp_dir = Path(tmp)
        shutil.copytree(PAPER_DIR / "figures", tmp_dir / "figures")
        for fname in ("math_commands.tex", "iclr2027_conference.sty", "iclr2027_conference.bst", "references.bib"):
            shutil.copy2(PAPER_DIR / fname, tmp_dir / fname)

        tex = tex_orig
        if preprint:
            if not re.search(r"^\s*\\iclrfinalcopy\b", tex, flags=re.MULTILINE):
                tex, n_sub = re.subn(
                    r"^%\s*\\iclrfinalcopy\b",
                    r"\\iclrfinalcopy",
                    tex,
                    count=1,
                    flags=re.MULTILINE,
                )
                if n_sub != 1:
                    raise RuntimeError("Could not locate `\\iclrfinalcopy` directive in paper/main.tex")
        else:
            if re.search(r"^\s*\\iclrfinalcopy\b", tex, flags=re.MULTILINE):
                tex, n_sub = re.subn(
                    r"^[ \t]*\\iclrfinalcopy\b",
                    r"% \\iclrfinalcopy",
                    tex,
                    count=1,
                    flags=re.MULTILINE,
                )
                if n_sub != 1:
                    raise RuntimeError("Could not disable `\\iclrfinalcopy` in paper/main.tex")

        (tmp_dir / "main.tex").write_text(tex, encoding="utf-8")
        log_text = compile_in_dir(tmp_dir)
        check_log_clean(log_text, "preprint" if preprint else "double-blind")
        shutil.copy2(tmp_dir / "main.pdf", out_pdf)

    if shutil.which("pdftotext"):
        p1 = subprocess.check_output(["pdftotext", "-f", "1", "-l", "1", str(out_pdf), "-"], text=True)
        p10 = subprocess.check_output(["pdftotext", "-f", "10", "-l", "10", str(out_pdf), "-"], text=True)
        p10_compact = re.sub(r"\s+", "", p10).upper()
        if "AIUSESTATEMENT" not in p10_compact or "REPRODUCIBILITYSTATEMENT" not in p10_compact or "6CONCLUSION" in p10_compact:
            raise RuntimeError(f"{out_pdf.name} exceeded 9.0-page main body limit! Page 10 text:\n{p10[:400]}")
        if preprint:
            if "Preprint" not in p1:
                raise RuntimeError("Preprint running header missing on page 1 of preprint.pdf")
        else:
            for pg_lbl, pg_txt in (("page 1", p1), ("page 10", p10)):
                if "Under review as a conference paper at ICLR 2027" not in pg_txt:
                    raise RuntimeError(f"ICLR double-blind running header missing on {pg_lbl} of {out_pdf.name}")
            txt = subprocess.check_output(["pdftotext", str(out_pdf), "-"], text=True)
            for token in FORBIDDEN_BLIND_TOKENS:
                if token.lower() in txt.lower():
                    raise RuntimeError(f"Anonymity leak in rendered {out_pdf.name}: {token!r}")

    mode = "preprint" if preprint else "double-blind"
    print(f"Built clean {mode} PDF: {out_pdf} ({out_pdf.stat().st_size // 1024} KB, 0 warnings/hbox)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind", action="store_true", help="Also build double-blind paper/review.pdf")
    parser.add_argument(
        "--blind-main",
        action="store_true",
        help="Write the double-blind conference build directly to paper/main.pdf instead of preprint",
    )
    parser.add_argument("--preprint", action="store_true", help="Also write a copy of the preprint to paper/preprint.pdf")
    parser.add_argument("--bundle", action="store_true", help="Also export double-blind source and supplementary zips")
    args = parser.parse_args()

    if args.blind_main:
        build_pdf(preprint=False, out_pdf=PAPER_DIR / "main.pdf")
    else:
        build_pdf(preprint=True, out_pdf=PAPER_DIR / "main.pdf")

    if args.preprint:
        build_pdf(preprint=True, out_pdf=PAPER_DIR / "preprint.pdf")
    if args.blind or args.bundle:
        blind_target = PAPER_DIR / ("main.pdf" if args.blind_main else "review.pdf")
        if not args.blind_main:
            build_pdf(preprint=False, out_pdf=blind_target)
        if args.bundle:
            export_blind_zip(PAPER_DIR / "iclr2027_anonymous_source.zip")
            export_blind_supplementary_zip(
                PAPER_DIR / "iclr2027_anonymous_supplementary.zip",
                blind_pdf=blind_target,
            )


if __name__ == "__main__":
    main()
