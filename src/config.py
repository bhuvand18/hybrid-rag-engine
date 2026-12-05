"""Central config + secrets loader. Every module reads settings through here."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Optional[str] = None) -> dict:
    """Load YAML config (and .env) and return it as a dict."""
    load_dotenv(PROJECT_ROOT / ".env")
    cfg_path = Path(path or os.getenv("RAG_CONFIG") or PROJECT_ROOT / "configs" / "config.yaml")
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file is empty or invalid: {cfg_path}. Paste the YAML and save (Ctrl+S).")
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg
    # with open(cfg_path, "r", encoding="utf-8") as f:
    #     cfg = yaml.safe_load(f)
    # cfg["_project_root"] = str(PROJECT_ROOT)
    # return cfg


def resolve_path(p: str) -> Path:
    """Resolve a config-relative path against the project root."""
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key