"""Pre-push & CI secret hygiene scanner for Tuning LLM to Jev.

Scans tracked/repository text files and .ipynb notebooks for leaked API tokens,
private keys, hardcoded credentials, or unstripped sensitive notebook outputs.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("GitHub classic PAT", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained PAT", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("OpenAI/OpenRouter-style sk key", re.compile(r"\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("Private Key Header", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----")),
    ("Kaggle API Token Prefix", re.compile(r"\bKGAT_[A-Za-z0-9_-]{16,}")),
    (
        "Hardcoded Credential Assignment",
        re.compile(
            r"""(?i)\b(?:HF_TOKEN|KAGGLE_API_TOKEN|KAGGLE_KEY|OPENROUTER_API_KEY|TYPESAFE_API_KEY|GH_TOKEN)\s*=\s*["'](?!(?:hf_your_token_here|\s*|<))[^"'\s]{12,}["']"""
        ),
    ),
]

FORBIDDEN_TRACKED_NAMES = {".env", "kaggle.json", "access_token", ".env.local", ".env.prod"}

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "kaggle_local_working",
    "kaggle_local_tmp",
    "skills",  # Third-party skills scanned separately if needed; custom skills scanned explicitly below
}


def iter_candidate_files(root: Path) -> List[Path]:
    # Inside a real Git repo, respect .gitignore so a local gitignored .env works
    # while still catching any tracked/staged .env or secret in unignored files.
    if (root / ".git").exists():
        try:
            out_tracked = subprocess.check_output(
                ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
                text=True,
            )
            out_staged = subprocess.check_output(
                ["git", "-C", str(root), "diff", "--cached", "--name-only"],
                text=True,
            )
            seen = set()
            files: List[Path] = []
            for rel in out_tracked.splitlines() + out_staged.splitlines():
                if not rel or rel in seen:
                    continue
                seen.add(rel)
                p = root / rel
                if not p.is_file():
                    continue
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".pyc", ".safetensors", ".gguf", ".bin"}:
                    continue
                files.append(p)
            return files
        except Exception:
            pass

    files = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            # Still scan our custom project skills inside skills/
            if (
                len(rel_parts) >= 2
                and rel_parts[0] == "skills"
                and rel_parts[1] in {"kaggle-dual-t4-training", "jev-decision-tuning", "egm-workflow"}
            ):
                files.append(p)
            continue
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".pyc", ".safetensors", ".gguf", ".bin"}:
            continue
        files.append(p)
    return files


def scan_repository(root: Path = Path("."), allow_notebook_outputs: bool = False) -> List[str]:
    findings: List[str] = []
    for f in iter_candidate_files(root):
        if f.name in FORBIDDEN_TRACKED_NAMES:
            findings.append(f"Forbidden credential file present: {f.as_posix()}")
            continue

        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        # Also check notebook cell outputs explicitly
        if f.suffix.lower() == ".ipynb" and not allow_notebook_outputs:
            try:
                nb = json.loads(text)
                for idx, cell in enumerate(nb.get("cells", [])):
                    if cell.get("outputs"):
                        findings.append(
                            f"Notebook {f.as_posix()} cell {idx} contains non-empty outputs; strip outputs before pushing."
                        )
            except json.JSONDecodeError:
                findings.append(f"Invalid JSON in notebook: {f.as_posix()}")

        for label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                snippet = match.group(0)
                if "your_token_here" in snippet or "example" in snippet.lower():
                    continue
                findings.append(f"{label} detected in {f.as_posix()}: {snippet[:10]}***")
    return findings


def main() -> int:
    findings = scan_repository(Path("."))
    if findings:
        print("SECRET SCAN FAILED:")
        for item in findings:
            print("  -", item)
        return 1
    print("SECRET SCAN PASSED: 0 leaks and 0 unstripped notebook outputs found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
