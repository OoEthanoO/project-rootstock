"""Exports Apple Notes to data/notes.jsonl, on this Mac, through Notes' own scripting.

macOS asks once for permission to control Notes. Each line has a note's title,
folder, modification date and plain text. Notes in "Recently Deleted" are left
out. Nothing leaves the machine.

    .venv/bin/python ingest/notes.py
"""

import json
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "notes.jsonl"

SCRIPT = r"""
const Notes = Application('Notes');
const out = [];
for (const folder of Notes.folders()) {
  const folderName = folder.name();
  if (folderName === 'Recently Deleted') continue;
  const notes = folder.notes;
  const names = notes.name(), texts = notes.plaintext(), dates = notes.modificationDate();
  for (let i = 0; i < names.length; i++) {
    out.push({title: names[i], folder: folderName, modified: dates[i].toISOString(), text: texts[i]});
  }
}
JSON.stringify(out);
"""


def main() -> None:
    result = subprocess.run(["osascript", "-l", "JavaScript", "-e", SCRIPT], capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise SystemExit(f"Notes export failed: {result.stderr.strip()}")
    notes = json.loads(result.stdout)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        for note in notes:
            f.write(json.dumps(note, ensure_ascii=False) + "\n")
    words = sum(len(n["text"].split()) for n in notes)
    print(f"{len(notes)} notes, {words} words -> {OUT}")


if __name__ == "__main__":
    main()
