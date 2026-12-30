"""Decompose reported utility using the repository's aggregate table only."""
from pathlib import Path
import json
import sys

record = json.loads(Path(sys.argv[1]).read_text())
arms = record["summary_by_arm"]
director = "C_hasa_cluster_transfer"
cost = record["config"]["cost_weight"]
savings = cost * (arms["A_flat_neutral"]["mean_action_cost"] - arms[director]["mean_action_cost"])
difference = record["paired_contrasts"]["utility_Cprot_minus_A"]["mean_diff"]
print("Reported aggregate utility difference, cost contribution and share", difference, savings, savings/difference)
for key in ["A_flat_neutral", "B_flat_hint", director]:
    print(key, "MAE pooled and real_full", arms[key]["mean_test_mae"], record["by_regime"]["real_full"][key]["mae"])
print("Input summaries are rounded. This check does not refit any model.")
