"""
Analyze experiment results from results.tsv.
Run: uv run python analyze.py
"""

import sys
from pathlib import Path

def analyze():
    results_path = Path(__file__).parent / "results.tsv"

    if not results_path.exists():
        print("No results.tsv found. Run some experiments first.")
        sys.exit(0)

    lines = results_path.read_text().strip().split("\n")
    if len(lines) < 2:
        print("No experiments logged yet.")
        sys.exit(0)

    header = lines[0].split("\t")
    experiments = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) >= len(header):
            experiments.append(dict(zip(header, fields)))

    total = len(experiments)
    kept = [e for e in experiments if e.get("status") == "KEPT"]
    discarded = [e for e in experiments if e.get("status") == "DISCARDED"]
    crashed = [e for e in experiments if e.get("status") == "CRASH"]

    print(f"\n{'='*60}")
    print(f"AUTORESEARCH EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(f"\nTotal experiments: {total}")
    print(f"  Kept:      {len(kept)}")
    print(f"  Discarded: {len(discarded)}")
    print(f"  Crashed:   {len(crashed)}")
    print(f"  Keep rate: {len(kept)/total*100:.1f}%")

    if kept:
        aucs = [float(e["val_auc"]) for e in kept]
        print(f"\nBest val_auc: {max(aucs)}")
        print(f"Improvement: {min(aucs)} -> {max(aucs)} (+{max(aucs)-min(aucs):.6f})")

        print(f"\nKept experiments (chronological):")
        print(f"{'#':<4} {'val_auc':<10} {'model_type':<25} {'description'}")
        print(f"{'-'*4} {'-'*10} {'-'*25} {'-'*40}")
        for e in kept:
            print(f"{e.get('experiment_num','?'):<4} {e['val_auc']:<10} {e.get('model_type','?'):<25} {e.get('description','')[:60]}")

    all_aucs = []
    for e in experiments:
        try:
            all_aucs.append(float(e["val_auc"]))
        except (ValueError, KeyError):
            pass

    if all_aucs:
        print(f"\nAll experiments AUC range: {min(all_aucs):.6f} to {max(all_aucs):.6f}")

    print()


if __name__ == "__main__":
    analyze()
