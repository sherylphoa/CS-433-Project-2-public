"""Build main.pdf from main.tex and the files in sections/.

Run from anywhere:      python build.py        (or: python report/build.py from the repo root)
Needs a LaTeX install (MacTeX on macOS, MiKTeX or TeX Live on Windows). No LaTeX? Upload
the repo's report/ and figures/ folders to Overleaf and set main.tex as the main file.

It runs pdflatex, bibtex, pdflatex, pdflatex (as in the course template), stops with the
LaTeX error if something is wrong, and prints the number of pages and of TODO markers.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUMBERS = HERE.parent / "experiments" / "make_report_numbers.py"
NEEDED = ["main.tex", "references.bib", "IEEEtran.cls", "IEEEtran.bst"]


def run(cmd, cwd=HERE):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def write_numbers():
    if not NUMBERS.exists():
        print("make_report_numbers.py not found: using the existing report/generated/ files.")
        return
    result = run([sys.executable, str(NUMBERS)], cwd=HERE.parent)
    print(result.stdout.strip())
    if result.returncode != 0:
        print("Warning: make_report_numbers.py failed, the existing report/generated/ files are used:")
        print(result.stderr.strip()[-600:])


def main():
    missing = [f for f in NEEDED if not (HERE / f).exists()]
    if missing:
        sys.exit(f"Missing in {HERE}: {', '.join(missing)}")
    for tool in ("pdflatex", "bibtex"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found. Install LaTeX (MacTeX / MiKTeX) or use Overleaf.")

    latex = ["pdflatex", "-interaction=nonstopmode", "main.tex"]
    for step in (latex, ["bibtex", "main"], latex, latex):
        result = run(step)
        if step[0] == "pdflatex" and result.returncode != 0:
            log = (HERE / "main.log").read_text(errors="ignore").splitlines()
            errors = [line for line in log if line.startswith("!")]
            print("LaTeX error:\n  " + "\n  ".join(errors[:5] or ["see main.log"]))
            sys.exit(1)
        if step[0] == "bibtex" and result.returncode != 0:
            print("Warning: bibtex reported a problem (check references.bib).")

    log = (HERE / "main.log").read_text(errors="ignore")
    pages = re.search(r"Output written on main\.pdf \((\d+) page", log)
    print(f"main.pdf written ({pages.group(1) if pages else '?'} pages)")
    for warning in sorted(set(re.findall(r"(?:Citation|Reference) `([^']+)' [^\n]*undefined", log))):
        print(f"Warning: undefined citation or reference: {warning}")
    if shutil.which("pdftotext"):
        text = run(["pdftotext", "main.pdf", "-"]).stdout
        print(f"TODO markers left in the PDF: {text.count('TODO')}")
    for ext in ("aux", "bbl", "blg", "log", "out"):
        (HERE / f"main.{ext}").unlink(missing_ok=True)


if __name__ == "__main__":
    main()