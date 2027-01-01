import re
import requests
import pandas as pd

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


def fetch_open_golf_events(keyword: str = "") -> list:
    """
    Fetches open Kalshi events and filters for golf / PGA Tour markets.
    Returns a list of dicts: [{"event_ticker": ..., "title": ...}, ...]
    """
    events = []
    cursor = None
    golf_terms = ("pga", "golf", "masters", "u.s. open", "open championship", "ryder", "american express", "genesis", "players", "arnold palmer", "wm phoenix")

    for _ in range(5):  # Page up to 1,000 open events
        params = {"status": "open", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        resp = requests.get(f"{BASE_URL}/events", params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        for ev in data.get("events", []):
            title = (ev.get("title") or "").strip()
            ticker = (ev.get("event_ticker") or "").strip()
            text = f"{title} {ticker}".lower()

            if keyword.strip():
                if keyword.lower() in text:
                    events.append({"event_ticker": ticker, "title": title})
            elif any(term in text for term in golf_terms):
                events.append({"event_ticker": ticker, "title": title})

        cursor = data.get("cursor")
        if not cursor:
            break

    return events


def _infer_market_type(title: str, event_ticker: str) -> str:
    combined = f"{title} {event_ticker}".lower()
    if "top 5" in combined or "top5" in combined:
        return "top5"
    if "top 10" in combined or "top10" in combined:
        return "top10"
    if "top 20" in combined or "top20" in combined:
        return "top20"
    if "cut" in combined:
        return "make_cut"
    return "win"


def fetch_kalshi_event_markets(event_ticker: str) -> pd.DataFrame:
    """
    Pulls all open markets for a specific Kalshi event ticker and returns
    a DataFrame ready for edge_finder.evaluate_kalshi().
    """
    resp = requests.get(
        f"{BASE_URL}/markets",
        params={"event_ticker": event_ticker, "status": "open", "limit": 200},
        timeout=10,
    )
    resp.raise_for_status()
    markets = resp.json().get("markets", [])

    rows = []
    for m in markets:
        # Kalshi typically puts the golfer's name in yes_sub_title or subtitle
        player = (m.get("yes_sub_title") or m.get("subtitle") or m.get("title") or "").strip()
        # Clean trailing parentheticals or prefixes if present
        player = re.sub(r"^(Will |Yes:\s*)", "", player).strip()

        # Best executable price to buy YES (in cents). Fall back to last_price if ask is 0.
        yes_ask = m.get("yes_ask") or 0
        last_price = m.get("last_price") or 0
        price_cents = int(yes_ask if yes_ask > 0 else last_price)

        if not player or price_cents <= 0 or price_cents >= 100:
            continue

        rows.append({
            "player": player,
            "market": _infer_market_type(m.get("title", ""), event_ticker),
            "price_cents": price_cents,
            "volume": int(m.get("volume") or 0),
            "ticker": m.get("ticker", ""),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Searching open Kalshi golf events...")
    found = fetch_open_golf_events()
    if not found:
        print("No open golf events found right now (try searching a keyword like 'PGA' or 'Masters').")
    else:
        for ev in found[:10]:
            print(f" - {ev['event_ticker']}: {ev['title']}")
