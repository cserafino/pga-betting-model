import math
import pandas as pd
from data_loader import load_field
from simulator import simulate_tournament


def american_to_implied(odds: int) -> float:
    """Converts American odds (e.g., -110, +250) to implied probability."""
    if odds > 0:
        return 100.0 / (odds + 100.0)
    return abs(odds) / (abs(odds) + 100.0)


def american_payout_multiplier(odds: int) -> float:
    """Returns net profit per $1 risked for American odds."""
    if odds > 0:
        return odds / 100.0
    return 100.0 / abs(odds)


def prob_to_american(p: float) -> str:
    """Converts a win probability (0-1) into fair American odds string."""
    if p <= 0 or p >= 1:
        return "N/A"
    if p >= 0.5:
        val = -round((p / (1 - p)) * 100)
        return f"{val}"
    val = round(((1 - p) / p) * 100)
    return f"+{val}"


def kalshi_taker_fee(price_dollars: float, multiplier: float = 1.0) -> float:
    """
    Standard Kalshi taker fee per contract: M * 0.07 * P * (1 - P).
    Peaks at $0.0175 per contract at $0.50.
    """
    return multiplier * 0.07 * price_dollars * (1.0 - price_dollars)


def evaluate_kalshi(sim_df: pd.DataFrame, markets: list, fee_mode: str = "taker") -> pd.DataFrame:
    """
    markets: list of dicts with {"player", "market" (win/top5/top10/top20/make_cut), "price_cents"}
    fee_mode: "taker" (includes 0.07*P*(1-P) fee) or "maker" (assumes $0 resting limit order)
    """
    rows = []
    prob_col_map = {
        "win": "win_prob",
        "top5": "top5_prob",
        "top10": "top10_prob",
        "top20": "top20_prob",
        "make_cut": "make_cut_prob",
    }

    for m in markets:
        match = sim_df[sim_df["player"] == m["player"]]
        if match.empty:
            continue
        col = prob_col_map[m["market"]]
        true_p = float(match[col].iloc[0])
        price = m["price_cents"] / 100.0
        fee = kalshi_taker_fee(price) if fee_mode == "taker" else 0.0
        total_cost = price + fee

        # Expected profit per $1 payout contract: (true_p * $1) - total_cost
        ev_per_contract = true_p - total_cost
        roi_pct = (ev_per_contract / total_cost) * 100 if total_cost > 0 else 0.0

        rows.append({
            "book": "Kalshi",
            "player": m["player"],
            "market": m["market"].upper(),
            "line": f"{m['price_cents']}¢ ({fee_mode})",
            "sim_prob": f"{true_p:.1%}",
            "fair_line": f"{true_p * 100:.1f}¢",
            "ev_pct": round(roi_pct, 2),
            "flag": "+EV BET" if roi_pct > 2.0 else "-",
        })
    return pd.DataFrame(rows)


def evaluate_novig(sim_df: pd.DataFrame, markets: list) -> pd.DataFrame:
    """
    markets: list of dicts with {"player", "market" (win/top5/top10/top20/make_cut), "american_odds"}
    """
    rows = []
    prob_col_map = {
        "win": "win_prob",
        "top5": "top5_prob",
        "top10": "top10_prob",
        "top20": "top20_prob",
        "make_cut": "make_cut_prob",
    }

    for m in markets:
        match = sim_df[sim_df["player"] == m["player"]]
        if match.empty:
            continue
        col = prob_col_map[m["market"]]
        true_p = float(match[col].iloc[0])
        odds = m["american_odds"]
        payout = american_payout_multiplier(odds)

        # EV per $1 risked = (win_prob * profit) - lose_prob
        roi_pct = ((true_p * payout) - (1.0 - true_p)) * 100

        rows.append({
            "book": "Novig",
            "player": m["player"],
            "market": m["market"].upper(),
            "line": f"+{odds}" if odds > 0 else f"{odds}",
            "sim_prob": f"{true_p:.1%}",
            "fair_line": prob_to_american(true_p),
            "ev_pct": round(roi_pct, 2),
            "flag": "+EV BET" if roi_pct > 2.0 else "-",
        })
    return pd.DataFrame(rows)


def evaluate_prizepicks(sim_df: pd.DataFrame) -> pd.DataFrame:
    """
    Flags Round 1 Score O/U props against standard PrizePicks breakeven thresholds:
      - 2-Pick Power Play (3x): 57.74% per leg
      - 5-Pick Flex Play (10x/2x/0.4x): 54.25% per leg
    """
    rows = []
    be_2power = 0.5774
    be_5flex = 0.5425

    for _, row in sim_df.iterrows():
        p_over = float(row["r1_over_prob"])
        p_under = float(row["r1_under_prob"])

        if p_over >= p_under:
            side, best_p = "OVER", p_over
        else:
            side, best_p = "UNDER", p_under

        # Edge above 2-Pick Power breakeven in percentage points
        edge_vs_2leg = (best_p - be_2power) * 100

        if best_p >= be_2power:
            flag = "2-PICK POWER (+EV)"
        elif best_p >= be_5flex:
            flag = "5-PICK FLEX ONLY"
        else:
            flag = "-"

        rows.append({
            "book": "PrizePicks",
            "player": row["player"],
            "market": "R1 STROKES",
            "line": f"{side} {row['pp_r1_line']}",
            "sim_prob": f"{best_p:.1%}",
            "fair_line": "57.7% (2P) / 54.3% (5F)",
            "ev_pct": round(edge_vs_2leg, 2),
            "flag": flag,
        })

    return pd.DataFrame(rows).sort_values("ev_pct", ascending=False)


if __name__ == "__main__":
    # 1. Load your field CSV and run the 10,000-iteration simulator
    field_df = load_field(source="csv", csv_path="data/raw/field.csv")

    r1_lines = {
        "Scottie Scheffler": 68.5,
        "Rory McIlroy": 69.5,
        "Matt Fitzpatrick": 69.5,
        "Ludvig Åberg": 69.5,
        "Tommy Fleetwood": 70.5,
    }

    sim_out = simulate_tournament(
        field=field_df,
        n_sims=10_000,
        field_avg_score=71.2,
        cut_rank=min(65, len(field_df)),
        r1_wave_adj={0: -0.3, 1: 0.5},  # Example: calm AM, windy PM
        r2_wave_adj={0: 0.0, 1: 0.0},
        r1_lines=r1_lines,
    )

    # 2. Sample lines you spotted on Kalshi & Novig (swap these for live odds each week)
    sample_kalshi = [
        {"player": "Scottie Scheffler", "market": "win", "price_cents": 22},
        {"player": "Rory McIlroy", "market": "top5", "price_cents": 52},
        {"player": "Matt Fitzpatrick", "market": "top10", "price_cents": 82},
    ]

    sample_novig = [
        {"player": "Scottie Scheffler", "market": "win", "american_odds": 350},
        {"player": "Rory McIlroy", "market": "top5", "american_odds": -105},
        {"player": "Tommy Fleetwood", "market": "top10", "american_odds": -350},
    ]

    kalshi_res = evaluate_kalshi(sim_out, sample_kalshi, fee_mode="taker")
    novig_res = evaluate_novig(sim_out, sample_novig)
    pp_res = evaluate_prizepicks(sim_out)

    print("\n=== KALSHI EDGES (incl. taker fee) ===")
    print(kalshi_res.to_string(index=False))

    print("\n=== NOVIG EDGES ===")
    print(novig_res.to_string(index=False))

    print("\n=== PRIZEPICKS R1 STROKES (2-Leg Power & 5-Leg Flex) ===")
    print(pp_res.to_string(index=False))
