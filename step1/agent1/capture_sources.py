"""Capture immutable source evidence; does not modify the shared checkout."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = "4ab75ab69af354d6a0ab86aefa082d389b187127"
REPO = ROOT / "upstream" / "STGCN_IJCAI-18"
FILES = ["main.py", "README.md", "requirements.txt", "LICENSE",
         "data_loader/__init__.py", "data_loader/data_utils.py",
         "models/base_model.py", "models/layers.py", "models/trainer.py",
         "models/tester.py", "utils/__init__.py", "utils/math_utils.py",
         "utils/math_graph.py"]


def main():
    records = []
    for name in FILES:
        content = subprocess.check_output(["git", "-C", str(REPO), "show", f"{COMMIT}:{name}"])
        target = HERE / "sources" / "upstream" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        records.append({"path": target.relative_to(ROOT).as_posix(),
                        "upstream_path": name,
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "url": f"https://github.com/VeritasYin/STGCN_IJCAI-18/blob/{COMMIT}/{name}"})
    paper = HERE / "sources" / "yu2018-stgcn-ijcai.pdf"
    lock = {"commit": COMMIT, "repository": "https://github.com/VeritasYin/STGCN_IJCAI-18",
            "source_files": records,
            "paper": {"url": "https://ijcai.org/proceedings/2018/0505.pdf",
                      "path": paper.relative_to(ROOT).as_posix(),
                      "sha256": hashlib.sha256(paper.read_bytes()).hexdigest()}}
    (HERE / "source-lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Captured {len(records)} files from {COMMIT}; paper hash recorded.")


if __name__ == "__main__":
    main()
