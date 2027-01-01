import base64
import hashlib
import json
import time
from urllib.parse import quote, unquote

import pandas as pd
import requests
from cryptography.hazmat.primitives import serialization

NOVIG_HOST = "https://api.novig.com"


def _canonical_query(raw_query: str) -> str:
    if not raw_query:
        return ""
    pairs = []
    for part in raw_query.split("&"):
        if "=" in part:
            k, v = part.split("=", 1)
        else:
            k, v = part, ""
        k_enc = quote(unquote(k), safe="-._~")
        v_enc = quote(unquote(v), safe="-._~")
        pairs.append((k_enc, v_enc))
    pairs.sort(key=lambda x: (x[0].encode("utf-8"), x[1].encode("utf-8")))
    return "&".join(f"{k}={v}" for k, v in pairs)


def novig_call(key_id: str, pem_str: str, method: str, path: str, query: str = "", body=None):
    private_key = serialization.load_pem_private_key(pem_str.encode("utf-8"), password=None)
    raw_body = b"" if body is None else json.dumps(body, separators=(",", ":")).encode("utf-8")
    body_hash = hashlib.sha256(raw_body).hexdigest()

    ts = str(int(time.time() * 1000))
    canon_q = _canonical_query(query)
    canon_str = "\n".join([
        "NOVIG-V3",
        ts,
        method.upper(),
        path,
        canon_q,
        body_hash,
    ])

    sig_bytes = private_key.sign(canon_str.encode("utf-8"))
    sig_b64 = base64.b64encode(sig_bytes).decode("ascii")

    headers = {
        "Novig-Key-Id": key_id,
        "Novig-Timestamp": ts,
        "Novig-Signature": sig_b64,
    }
    if body is not None:
        headers["Content-Type"] = "application/json"

    url = f"{NOVIG_HOST}{path}" + (f"?{canon_q}" if canon_q else "")
    resp = requests.request(method.upper(), url, headers=headers, data=raw_body if body is not None else None, timeout=10)
    resp.raise_for_status()
    return resp.json()


def test_connection(key_id: str, pem_str: str) -> bool:
    res = novig_call(key_id, pem_str, "POST", "/v3/echo", body={"hello": "world"})
    return res == {"hello": "world"}


def fetch_novig_leagues(key_id: str, pem_str: str) -> list:
    data = novig_call(key_id, pem_str, "GET", "/v3/types/leagues")
    return data.get("items", data) if isinstance(data, dict) else data


def fetch_novig_markets(key_id: str, pem_str: str, league: str = "PGA", limit: int = 50) -> pd.DataFrame:
    query = f"league={league}&limit={limit}"
    data = novig_call(key_id, pem_str, "GET", "/v3/catalog/markets", query=query)
    items = data.get("items", [])

    rows = []
    for m in items:
        market_id = m.get("marketId") or m.get("id")
        outcomes = m.get("outcomes", [])
        if not market_id or len(outcomes) < 2:
            continue

        book = novig_call(key_id, pem_str, "GET", f"/v3/catalog/markets/{market_id}/book", query="depth=1")
        orders_map = book.get("orders", {})

        for i, out in enumerate(outcomes):
            other = outcomes[1 - i] if len(outcomes) == 2 else None
            if not other:
                continue
            other_bids = orders_map.get(other.get("outcomeId"), [])
            if not other_bids:
                continue
            best_other_bid = float(other_bids[0]["price"])
            price_prob = round(1.0 - best_other_bid, 4)
            if 0 < price_prob < 1:
                american = int(round((100 / price_prob) - 100)) if price_prob < 0.5 else int(round(-100 * price_prob / (1 - price_prob)))
                rows.append({
                    "player": out.get("name", ""),
                    "market": m.get("marketType", "win"),
                    "american_odds": american,
                    "implied_prob": price_prob,
                    "size": other_bids[0].get("qty", 0),
                })

    return pd.DataFrame(rows)
