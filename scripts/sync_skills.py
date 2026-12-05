"""Reproduce the full 1,095-skill skills/ directory from skills/MANIFEST.json."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def sync_skills(manifest_path: Path = Path("skills/MANIFEST.json"), dest_root: Path = Path("skills")) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dest_root.mkdir(parents=True, exist_ok=True)
    added = 0

    with tempfile.TemporaryDirectory(prefix="jev_skills_") as tmp_dir:
        tmp = Path(tmp_dir)
        for src in manifest["upstream_sources"]:
            clone_dir = tmp / src["name"]
            print(f"Fetching {src['repo']} ({src['sparse_path']})...")
            subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", src["repo"], str(clone_dir)],
                check=True,
            )
            subprocess.run(["git", "-C", str(clone_dir), "sparse-checkout", "set", src["sparse_path"]], check=True)
            src_skills = clone_dir / src["sparse_path"]
            for skill_md in sorted(src_skills.rglob("SKILL.md")):
                skill_dir = skill_md.parent
                target_dir = dest_root / skill_dir.name
                if target_dir.exists():
                    continue
                shutil.copytree(skill_dir, target_dir)
                added += 1

    print(f"Sync complete: added {added} upstream skills into {dest_root}.")
    return added


if __name__ == "__main__":
    sync_skills()
