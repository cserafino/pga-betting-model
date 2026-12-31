import numpy as np
import pandas as pd


def load_sample_field(n_players: int = 144, seed: int = 42) -> pd.DataFrame:
    """
    Generates a sample PGA Tour field with Strokes Gained baselines.
    Replace this with your real DataGolf / ShotLink CSV or API pull.
    """
    rng = np.random.default_rng(seed)

    sg_ott = rng.normal(0.0, 0.45, n_players)
    sg_app = rng.normal(0.0, 0.55, n_players)
    sg_arg = rng.normal(0.0, 0.30, n_players)
    sg_putt = rng.normal(0.0, 0.35, n_players)

    star_names = [
        "Scottie Scheffler",
        "Rory McIlroy",
        "Xander Schauffele",
        "Collin Morikawa",
        "Ludvig Åberg",
    ]
    names = star_names + [f"Player_{i+1}" for i in range(n_players - len(star_names))]

    sg_app[:5] = [1.45, 0.85, 1.10, 1.25, 0.90]
    sg_ott[:5] = [0.95, 1.20, 0.70, 0.35, 0.95]
    sg_putt[:5] = [0.20, 0.30, 0.40, -0.05, 0.25]

    wave = rng.integers(0, 2, n_players)

    return pd.DataFrame({
        "player": names,
        "sg_ott": sg_ott,
        "sg_app": sg_app,
        "sg_arg": sg_arg,
        "sg_putt": sg_putt,
        "std_dev": rng.uniform(2.6, 3.1, n_players),
        "wave": wave,
    })


def simulate_tournament(
    field: pd.DataFrame,
    n_sims: int = 10_000,
    course_par: int = 72,
    field_avg_score: float = 71.2,
    cut_rank: int = 65,
    course_weights: dict = None,
    r1_wave_adj: dict = None,
    r2_wave_adj: dict = None,
    r1_lines: dict = None,
    seed: int = 123,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_players = len(field)

    if course_weights is None:
        course_weights = {"ott": 1.0, "app": 1.15, "arg": 0.9, "putt": 0.85}
    if r1_wave_adj is None:
        r1_wave_adj = {0: 0.0, 1: 0.0}
    if r2_wave_adj is None:
        r2_wave_adj = {0: 0.0, 1: 0.0}

    weighted_sg = (
        field["sg_ott"].values * course_weights["ott"]
        + field["sg_app"].values * course_weights["app"]
        + field["sg_arg"].values * course_weights["arg"]
        + field["sg_putt"].values * course_weights["putt"]
    )

    base_mean = field_avg_score - weighted_sg
    std = field["std_dev"].values[:, None]

    wave = field["wave"].values
    r1_adj = np.array([r1_wave_adj[w] for w in wave])[:, None]
    r2_adj = np.array([r2_wave_adj[w] for w in wave])[:, None]

    r1 = np.rint(rng.normal(base_mean[:, None] + r1_adj, std, (n_players, n_sims)))
    r2 = np.rint(rng.normal(base_mean[:, None] + r2_adj, std, (n_players, n_sims)))
    r3 = np.rint(rng.normal(base_mean[:, None], std, (n_players, n_sims)))
    r4 = np.rint(rng.normal(base_mean[:, None], std, (n_players, n_sims)))

    score_36 = r1 + r2
    cut_threshold = np.partition(score_36, cut_rank - 1, axis=0)[cut_rank - 1, :]
    made_cut = score_36 <= cut_threshold
    score_72 = np.where(made_cut, score_36 + r3 + r4, 999.0)

    win_shares = np.zeros(n_players)
    top5_shares = np.zeros(n_players)
    top10_shares = np.zeros(n_players)
    top20_shares = np.zeros(n_players)

    for s in range(n_sims):
        scores = score_72[:, s]
        order = np.argsort(scores)
        sorted_scores = scores[order]

        for target, accumulator in [
            (1, win_shares),
            (5, top5_shares),
            (10, top10_shares),
            (20, top20_shares),
        ]:
            if target > n_players:
                continue
            cutoff_score = sorted_scores[target - 1]
            strictly_better = scores < cutoff_score
            tied_at_cutoff = scores == cutoff_score

            accumulator[strictly_better] += 1.0
            spots_left = target - strictly_better.sum()
            n_tied = tied_at_cutoff.sum()
            if spots_left > 0 and n_tied > 0:
                accumulator[tied_at_cutoff] += spots_left / n_tied

    results = field[["player", "wave"]].copy()
    results["exp_r1_score"] = np.round(r1.mean(axis=1), 2)
    results["win_prob"] = win_shares / n_sims
    results["top5_prob"] = top5_shares / n_sims
    results["top10_prob"] = top10_shares / n_sims
    results["top20_prob"] = top20_shares / n_sims
    results["make_cut_prob"] = made_cut.mean(axis=1)
    results["kalshi_win_¢"] = np.round(results["win_prob"] * 100, 1)
    results["kalshi_cut_¢"] = np.round(results["make_cut_prob"] * 100, 1)

    pp_lines = []
    p_over = []
    p_under = []
    for i, row in field.iterrows():
        if r1_lines and row["player"] in r1_lines:
            line = r1_lines[row["player"]]
        else:
            line = np.floor(results.loc[i, "exp_r1_score"]) + 0.5
        pp_lines.append(line)
        p_over.append(np.mean(r1[i, :] > line))
        p_under.append(np.mean(r1[i, :] < line))

    results["pp_r1_line"] = pp_lines
    results["r1_over_prob"] = np.round(p_over, 4)
    results["r1_under_prob"] = np.round(p_under, 4)

    results["pp_2leg_flag"] = np.where(
        (results["r1_over_prob"] >= 0.5774),
        "OVER (>57.7%)",
        np.where((results["r1_under_prob"] >= 0.5774), "UNDER (>57.7%)", "-"),
    )

    return results.sort_values("win_prob", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from data_loader import load_field
    field_df = load_field(source="csv", csv_path="data/raw/field.csv")

    sim_out = simulate_tournament(
        field=field_df,
        n_sims=10_000,
        field_avg_score=71.2,
        cut_rank=min(65, len(field_df)),
        r1_wave_adj={0: -0.3, 1: 0.5},
        r2_wave_adj={0: 0.0, 1: 0.0},
        r1_lines={
            "Scottie Scheffler": 68.5,
            "Rory McIlroy": 69.5,
            "Xander Schauffele": 69.5,
        },
    )

    cols = [
        "player",
        "wave",
        "win_prob",
        "top5_prob",
        "top10_prob",
        "top20_prob",
        "make_cut_prob",
        "exp_r1_score",
        "pp_r1_line",
        "r1_over_prob",
        "r1_under_prob",
        "pp_2leg_flag",
    ]
    print(sim_out[cols].head(10).to_string(index=False))
