import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_causal_fatigue_and_milp_metrics():
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    assert m["scale"]["matches"] == 149
    assert m["scale"]["team_match_observations"] == 298
    assert m["scale"]["substitutions_analyzed"] >= 1000
    assert m["scale"]["eligible_milp_players"] >= 300
    assert m["causal_substitutions"]["psm_matched_pairs"] >= 50
    for fname in ["4-3-3", "3-4-2-1", "4-2-3-1"]:
        xi = m["milp_squad_optimizer"][fname]
        assert len(xi["players"]) == 10
        assert xi["sum_vaep_p90"] > 4.0
        # Enforce max 2 players per team constraint
        teams = [p["team"] for p in xi["players"]]
        assert max(teams.count(t) for t in set(teams)) <= 2


def test_outputs_and_10_amoled_visuals():
    for fn in ["minute_fatigue_curves.csv", "causal_sub_att_results.csv", "milp_optimal_xis.csv", "super_sub_leaderboard.csv"]:
        df = pd.read_csv(ROOT / "outputs" / fn)
        assert len(df) > 0
    figs = list((ROOT / "outputs" / "figures").glob("*.png"))
    assert len(figs) == 10
    for f in figs:
        assert f.stat().st_size > 25_000
