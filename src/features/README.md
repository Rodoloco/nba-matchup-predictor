# features

silver -> gold. Builds gold.matchup_features and gold.matchup_labels.
Every function here must be leakage-safe (see PLAN.md section 3): a
feature for game_id X may only use data dated strictly before X's
game_date. Covered by tests/test_features_no_leakage.py.
