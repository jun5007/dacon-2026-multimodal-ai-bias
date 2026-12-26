"""Check repository structure without importing models or accessing DACON data."""
import ast
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
errors = []
counts = {"python": 0, "notebook": 0, "local_links": 0}
blocked = {".csv", ".xlsx", ".zip", ".parquet", ".pt", ".pth", ".safetensors", ".pkl", ".joblib"}
for name in filter(None, tracked):
    path = ROOT / name
    if path.suffix.lower() in blocked or (name.startswith("data/") and name != "data/README.md"):
        errors.append(f"{name}: unexpected tracked dataset or artifact")
    if name == "scripts/verify_portfolio.py" or path.suffix not in {".py", ".ipynb", ".md"}:
        continue
    try:
        source = path.read_text(encoding="utf-8-sig")
        if path.suffix == ".py":
            ast.parse(source, filename=name)
            counts["python"] += 1
        elif path.suffix == ".ipynb":
            nb = json.loads(source)
            if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list):
                raise ValueError("expected notebook format 4")
            for cell in nb["cells"]:
                if cell.get("cell_type") not in {"code", "markdown", "raw"} or not isinstance(cell.get("source"), (str, list)):
                    raise ValueError("invalid notebook cell")
                if cell.get("cell_type") == "code" and cell.get("outputs"):
                    raise ValueError("saved notebook output should be cleared")
            counts["notebook"] += 1
        elif name == "README.md":
            for link in re.findall(r"\]\(([^)\s]+)\)", source):
                target = unquote(link.split("#", 1)[0])
                if not target or ":" in target or target.startswith("/"):
                    continue
                if not (path.parent / target).exists():
                    errors.append(f"{name}: missing relative target {target}")
                counts["local_links"] += 1
        if re.search(r"(?:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{60,}|sk-proj-[A-Za-z0-9_-]{30,}|AKIA[A-Z0-9]{16})", source):
            errors.append(f"{name}: potential credential pattern")
    except (ValueError, SyntaxError, OSError, KeyError, TypeError) as exc:
        errors.append(f"{name}: {exc}")
print(json.dumps(counts, ensure_ascii=False))
if errors:
    print("\n".join(errors))
    raise SystemExit(1)
print("Static portfolio checks passed; model execution and score reproduction are not tested.")
