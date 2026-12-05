"""In-memory Kaggle CLI runner loading .env credentials safely (never prints secrets)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict


def load_env_in_memory(env_path: Path = Path(".env")) -> Dict[str, str]:
    env = os.environ.copy()
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and not env.get(key):
                env[key] = val
    return env


def _run_kaggle(args: list[str], env: Dict[str, str]) -> int:
    proc = subprocess.run([sys.executable, "-m", "kaggle", *args], env=env)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe Kaggle Dual-T4 CLI wrapper.")
    parser.add_argument("action", choices=["check", "push", "status", "pull-output", "quota"])
    parser.add_argument("--kernel-id", default="prathmeshtalhande/jev-llm-dual-t4-master-training")
    parser.add_argument("--notebooks-dir", default="notebooks")
    parser.add_argument("--out-dir", default="outputs/kaggle_run")
    args = parser.parse_args()

    env = load_env_in_memory(Path(".env"))
    has_token = bool(env.get("KAGGLE_API_TOKEN")) or (Path.home() / ".kaggle" / "access_token").exists() or bool(env.get("KAGGLE_KEY"))
    if not has_token:
        print("Kaggle credentials not found in .env (KAGGLE_API_TOKEN) or ~/.kaggle/access_token (or run `kaggle auth login`).")
        return 1

    if args.action == "check":
        subprocess.run([sys.executable, "scripts/secret_scan.py"], check=True)
        return _run_kaggle(["kernels", "list", "--mine", "--page-size", "3"], env)

    if args.action == "quota":
        for k, v in env.items():
            if k not in os.environ and v:
                os.environ[k] = v
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        print(api.quota_view())
        return 0

    if args.action == "push":
        subprocess.run([sys.executable, "scripts/secret_scan.py"], check=True)
        return _run_kaggle(
            ["kernels", "push", "-p", args.notebooks_dir, "--accelerator", "NvidiaTeslaT4"],
            env,
        )

    if args.action == "status":
        return _run_kaggle(["kernels", "status", args.kernel_id], env)

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rc = _run_kaggle(["kernels", "output", args.kernel_id, "-p", str(out_path)], env)
    if rc == 0:
        try:
            from scripts.secret_scan import scan_repository
        except ImportError:
            from secret_scan import scan_repository

        leaks = scan_repository(out_path, allow_notebook_outputs=True)
        if leaks:
            print("WARNING: Secret pattern detected in downloaded Kaggle outputs:")
            for item in leaks:
                print("  -", item)
            return 1
        print(f"Pulled Kaggle outputs verified clean (0 token leaks in {out_path}).")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
