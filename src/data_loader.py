import os
import requests
import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

DATAGOLF_BASE = "https://feeds.datagolf.com"


def _normalize_name(name: str) -> str:
    """Converts 'Scheffler, Scottie' -> 'Scottie Scheffler' for clean matching."""
    name = str(name).strip()
    if "," in name:
        last, first = name.split(",", 1)
        return f"{first.strip()} {last.strip()}"
    return name


def load_from_datagolf(tour: str = "pga", default_std_dev: float = 2.85) -> pd.DataFrame:
    """
    Pulls the current week's tournament field (with AM/PM wave splits)
    and player Strokes Gained skill ratings from the DataGolf API.
    Requires DATAGOLF_API_KEY in your .env file.
    """
    api_key = os.getenv("DATAGOLF_API_KEY")
    if not api_key:
        raise ValueError("Missing DATAGOLF_API_KEY in your .env file.")

    # 1. Fetch player skill ratings (SG: OTT, APP, ARG, Putt)
    skill_url = f"{DATAGOLF_BASE}/preds/skill-ratings"
    skill_resp = requests.get(
        skill_url, params={"display": "value", "file_format": "json", "key": api_key}, timeout=15
    )
    skill_resp.raise_for_status()
    skills_df = pd.DataFrame(skill_resp.json().get("players", []))

    # 2. Fetch current tournament field & R1 tee-time waves
    field_url = f"{DATAGOLF_BASE}/field-updates"
    field_resp = requests.get(
        field_url, params={"tour": tour, "file_format": "json", "key": api_key}, timeout=15
    )
    field_resp.raise_for_status()
    field_json = field_resp.json()
    field_df = pd.DataFrame(field_json.get("field", []))

    # Merge field with skill ratings on dg_id
    merged = field_df.merge(
        skills_df[["dg_id", "sg_ott", "sg_app", "sg_arg", "sg_putt"]],
        on="dg_id",
        how="left",
    )

    # Map early/late wave to 0 (AM) / 1 (PM); default to 0 if tee times aren't posted yet
    if "r1_teetime" in merged.columns and merged["r1_teetime"].notna().any():
        # Simple split: before noon = 0 (AM), noon or later = 1 (PM)
        def parse_wave(val):
            try:
                hour = int(str(val).split(":")[0])
                return 0 if hour < 12 else 1
            except Exception:
                return 0
        wave_col = merged["r1_teetime"].apply(parse_wave)
    else:
        wave_col = 0

    out = pd.DataFrame({
        "player": merged["player_name"].apply(_normalize_name),
        "sg_ott": pd.to_numeric(merged["sg_ott"], errors="coerce").fillna(-0.15),
        "sg_app": pd.to_numeric(merged["sg_app"], errors="coerce").fillna(-0.15),
        "sg_arg": pd.to_numeric(merged["sg_arg"], errors="coerce").fillna(-0.10),
        "sg_putt": pd.to_numeric(merged["sg_putt"], errors="coerce").fillna(-0.10),
        "std_dev": default_std_dev,
        "wave": wave_col,
    })

    # Cache a snapshot to data/raw for inspection
    out.to_csv("data/raw/latest_field.csv", index=False)
    print(f"Loaded {len(out)} players for {field_json.get('event_name', 'Tournament')}.")
    return out


def load_from_csv(path: str = "data/raw/field.csv", default_std_dev: float = 2.85) -> pd.DataFrame:
    """
    Loads a local CSV containing player SG stats.
    Expected columns: player, sg_ott, sg_app, sg_arg, sg_putt (optional: std_dev, wave)
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    required = ["player", "sg_ott", "sg_app", "sg_arg", "sg_putt"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV {path} is missing required columns: {missing}")

    if "std_dev" not in df.columns:
        df["std_dev"] = default_std_dev
    if "wave" not in df.columns:
        df["wave"] = 0

    df["player"] = df["player"].apply(_normalize_name)
    return df[["player", "sg_ott", "sg_app", "sg_arg", "sg_putt", "std_dev", "wave"]]


def load_field(source: str = "auto", csv_path: str = "data/raw/field.csv") -> pd.DataFrame:
    """
    Unified loader used by simulator.py.
    source: 'datagolf', 'csv', or 'auto' (uses DataGolf if key exists, else CSV).
    """
    if source == "datagolf" or (source == "auto" and os.getenv("DATAGOLF_API_KEY")):
        return load_from_datagolf()
    if os.path.exists(csv_path):
        return load_from_csv(csv_path)
    raise FileNotFoundError(
        "No DATAGOLF_API_KEY found in .env and no CSV found at data/raw/field.csv."
    )


if __name__ == "__main__":
    # Quick standalone test: tries DataGolf first, falls back to local CSV
    df = load_field()
    print(df.head(10).to_string(index=False))
