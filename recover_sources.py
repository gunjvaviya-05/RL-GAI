
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Untitled53-2.ipynb"

if not NOTEBOOK.exists():
    raise FileNotFoundError(f"Notebook not found: {NOTEBOOK}")

with NOTEBOOK.open("r", encoding="utf-8") as f:
    notebook = json.load(f)

created = []
skipped = []
ignored = []

for index, cell in enumerate(notebook.get("cells", [])):
    if cell.get("cell_type") != "code":
        continue

    source = cell.get("source", "")
    if isinstance(source, list):
        source = "".join(source)

    lines = source.splitlines(keepends=True)
    if not lines:
        continue

    match = re.match(r"^\s*%%writefile\s+(.+?)\s*$", lines[0])
    if not match:
        continue

    relative_path = match.group(1).strip().strip("'\"")
    target = (ROOT / relative_path).resolve()

    # Only permit files inside this project.
    if target != ROOT and ROOT not in target.parents:
        ignored.append((index, relative_path, "outside project"))
        continue

    # Never overwrite existing project files.
    if target.exists():
        skipped.append((index, relative_path))
        continue

    target.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(lines[1:])

    # Remove any leading blank lines, not source code.
    body = body.lstrip("\r\n")
    target.write_text(body, encoding="utf-8")
    created.append((index, relative_path))

print("\n=== RECOVERY REPORT ===")

print(f"\nCreated: {len(created)}")
for index, path in created:
    print(f"  Cell {index}: {path}")

print(f"\nSkipped existing files: {len(skipped)}")
for index, path in skipped:
    print(f"  Cell {index}: {path}")

print(f"\nIgnored unsafe paths: {len(ignored)}")
for index, path, reason in ignored:
    print(f"  Cell {index}: {path} ({reason})")

print("\nRecovery finished. No notebook cells were executed.")
