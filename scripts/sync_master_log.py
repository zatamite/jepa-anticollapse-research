"""
Option 2 (100% Official, Zero Cookies, Zero Browser Tokens):
Rebuilds `results/JEPA_MASTER_LAB_LOG.md` by consolidating all
`results*/LAB_NOTE*.md` files (v1..v6 and any future v7+).

After running this script, update the single live Google Doc on Drive in-place:
    gdrive mutate update 1EZSSWHd8Foi7lE1p7fCoSffVASbBh1K2oHxOsu3x7Tc results/JEPA_MASTER_LAB_LOG.md

Attach `JEPA_Master_Lab_Log` to NotebookLM ONCE via "Add sources -> Drive",
then click "Sync" on that source whenever you want NotebookLM refreshed.
"""

import json
import re
from datetime import datetime
from pathlib import Path

STATE_PATH = Path("configs/master_log_drive.json")
OUT_MD = Path("results/JEPA_MASTER_LAB_LOG.md")


def find_lab_notes() -> list[tuple[str, Path]]:
    candidates: list[tuple[tuple[int, str], str, Path]] = []
    v1 = Path("results/LAB_NOTE.md")
    if v1.exists():
        candidates.append(((1, ""), "v1", v1))
    for p in Path(".").glob("results_v*/LAB_NOTE_v*.md"):
        m = re.search(r"v(\d+)([a-z0-9]*)", p.name.lower())
        if m:
            num, suffix = int(m.group(1)), m.group(2)
            ver = f"v{num}{suffix}"
            if all(v != ver for _, v, _ in candidates):
                candidates.append(((num, suffix), ver, p))
    candidates.sort(key=lambda item: item[0])
    return [(ver, p) for _, ver, p in candidates if p.exists()]


def build_master_log() -> Path:
    notes = find_lab_notes()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    header = [
        "# JEPA Anti-Collapse Research — Master Lab Log",
        "",
        f"**Last Synced:** {now}  ",
        "**GitHub Repo (Private):** https://github.com/zatamite/jepa-anticollapse-research  ",
        "**Google Drive Folder:** https://drive.google.com/drive/folders/14YvJqVfmSd9zXbTTq5s-SA8NaF4qSiGb  ",
        f"**Versions Included:** {', '.join(v for v, _ in notes)}",
        "",
        "---",
        "",
    ]
    sections = []
    for ver, path in notes:
        text = path.read_text(encoding="utf-8").strip()
        sections.append(f"## [{ver.upper()}] Source: `{path.as_posix()}`\n\n{text}")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(header) + "\n\n---\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"Built {OUT_MD} ({OUT_MD.stat().st_size:,} bytes, {len(notes)} versions: {', '.join(v for v, _ in notes)})")
    return OUT_MD


def main():
    md_path = build_master_log()
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        fid = state["drive_file_id"]
        print(f"Update live Google Doc in-place:\n  gdrive mutate update {fid} {md_path.as_posix()}")
        print(f"Google Doc URL: {state['url']}")


if __name__ == "__main__":
    main()
