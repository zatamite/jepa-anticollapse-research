"""
Simple, zero-browser-agent CLI helper to push LAB_NOTE / CSV / PNG results
directly into the JEPA Anti-Collapse Research & World Models Gemini Notebook
via `notebooklm-py`.

One-time setup (opens Chrome once to save session cookies locally):
    .venv\\Scripts\\python.exe scripts/push_to_notebook.py --login

Usage:
    # Push a single markdown/text/PDF/image file:
    .venv\\Scripts\\python.exe scripts/push_to_notebook.py results_v7/LAB_NOTE_v7.md --title "JEPA v7 Verdict"

    # Combine a LAB_NOTE + CSV tables into one clean source and push:
    .venv\\Scripts\\python.exe scripts/push_to_notebook.py results_v7/LAB_NOTE_v7.md results_v7/summary_v7.csv --combine --title "JEPA v7 Full Results"

    # List current sources in the notebook:
    .venv\\Scripts\\python.exe scripts/push_to_notebook.py --list
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_NOTEBOOK_ID = "08527ffa-3fea-459f-8b67-1123099ec939"


def notebooklm_exe() -> str:
    venv_cli = Path(sys.executable).parent / "notebooklm.exe"
    if venv_cli.exists():
        return str(venv_cli)
    venv_cli_posix = Path(sys.executable).parent / "notebooklm"
    if venv_cli_posix.exists():
        return str(venv_cli_posix)
    return "notebooklm"


def run_cli(args: list[str]) -> int:
    cmd = [notebooklm_exe(), *args]
    res = subprocess.run(cmd)
    return res.returncode


def main():
    parser = argparse.ArgumentParser(description="Push local JEPA research notes directly to Gemini Notebook / NotebookLM.")
    parser.add_argument("files", nargs="*", help="File path(s) to upload (.md, .txt, .csv, .pdf, .png).")
    parser.add_argument("-n", "--notebook", default=DEFAULT_NOTEBOOK_ID, help=f"Notebook ID (default: {DEFAULT_NOTEBOOK_ID})")
    parser.add_argument("--title", default=None, help="Source title in the notebook.")
    parser.add_argument("--combine", action="store_true", help="Combine multiple text/md/csv files into one Markdown source before pushing.")
    parser.add_argument("--login", action="store_true", help="Run one-time Google sign-in via Chrome and pin the default notebook.")
    parser.add_argument("--browser", default="chrome", choices=["chrome", "msedge", "chromium"], help="Browser for --login (default: chrome).")
    parser.add_argument("--list", action="store_true", help="List current sources in the notebook.")
    args = parser.parse_args()

    if args.login:
        rc = run_cli(["login", "--browser", args.browser])
        if rc == 0:
            run_cli(["use", args.notebook])
            print(f"\nAuthenticated and pinned notebook {args.notebook}.")
        sys.exit(rc)

    if args.list:
        sys.exit(run_cli(["source", "list", "--notebook", args.notebook]))

    if not args.files:
        parser.print_help()
        sys.exit(1)

    paths = [Path(f) for f in args.files]
    for p in paths:
        if not p.exists():
            print(f"Error: file not found: {p}", file=sys.stderr)
            sys.exit(1)

    if args.combine:
        parts = []
        for p in paths:
            content = p.read_text(encoding="utf-8")
            if p.suffix.lower() == ".csv":
                parts.append(f"## Raw Data: `{p.name}`\n\n```csv\n{content.strip()}\n```")
            else:
                parts.append(content.strip())
        combined = "\n\n---\n\n".join(parts) + "\n"
        title = args.title or paths[0].stem
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tmp:
            tmp.write(combined)
            tmp_path = tmp.name
        try:
            rc = run_cli(["source", "add", tmp_path, "--notebook", args.notebook, "--type", "file", "--title", title])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        sys.exit(rc)

    overall_rc = 0
    for p in paths:
        cmd = ["source", "add", str(p.resolve()), "--notebook", args.notebook, "--type", "file"]
        if args.title and len(paths) == 1:
            cmd.extend(["--title", args.title])
        rc = run_cli(cmd)
        if rc != 0:
            overall_rc = rc
    sys.exit(overall_rc)


if __name__ == "__main__":
    main()
