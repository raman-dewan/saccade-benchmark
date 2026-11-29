"""Download the Lund2013 image-viewing data into ./data/lund2013 (git-ignored).

Source: https://github.com/richardandersson/EyeMovementDetectorEvaluation (GPL-3.0; the
dataset is NOT redistributed by this repository). Only the image recordings used in
Andersson et al. (2017) and the Zemblys (2018) label fix are fetched (stimuli/videos are skipped).
The commit is pinned for reproducibility.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "https://github.com/richardandersson/EyeMovementDetectorEvaluation.git"
COMMIT = "3e12416ab3fd6254c81811cf03f8e5d67c5d7129"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "lund2013"
WANTED = {
    "annotated_data/data used in the article/img": "img",
    "annotated_data/fix_by_Zemblys2018": "fix",
}


def run(*cmd: str, cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    if (DEST / "img").exists() and any((DEST / "img").glob("*.mat")):
        print(f"Data already present in {DEST}; nothing to do.")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "repo"
        run("git", "clone", "--filter=blob:none", "--no-checkout", REPO, str(clone))
        run("git", "sparse-checkout", "init", "--no-cone", cwd=clone)
        run("git", "sparse-checkout", "set", *[f"/{p}/" for p in WANTED], "/LICENSE", cwd=clone)
        run("git", "checkout", COMMIT, cwd=clone)
        DEST.mkdir(parents=True, exist_ok=True)
        for src, dst in WANTED.items():
            shutil.copytree(clone / src, DEST / dst, dirs_exist_ok=True)
        shutil.copy(clone / "LICENSE", DEST / "LICENSE_GPL3.txt")
    for sub in WANTED.values():
        n = len(list((DEST / sub).glob("*.mat")))
        print(f"{sub}: {n} .mat files")
    for stray in DEST.rglob("readme.md"):
        stray.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
