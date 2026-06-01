#!/usr/bin/env python3
"""Monitor ideal_d6 and extreme_d6 training runs and produce analysis."""
import json
import os
from pathlib import Path
import pandas as pd
import numpy as np

def load_metrics_from_run(run_dir):
    """Load metrics from a training run directory."""
    matrix_summary = Path(run_dir) / "sar_detection_matrix_summary.json"
    if not matrix_summary.exists():
        return None
    
    with open(matrix_summary) as f:
        data = json.load(f)
    return data

def analyze_seed_pair(seed1_dir, seed2_dir, exp1_name, exp2_name):
    """Compare two experiment runs."""
    m1 = load_metrics_from_run(seed1_dir)
    m2 = load_metrics_from_run(seed2_dir)
    
    if m1 is None or m2 is None:
        return None
    
    results = {
        "experiment_1": exp1_name,
        "experiment_2": exp2_name,
        "seed_1_dir": str(seed1_dir),
        "seed_2_dir": str(seed2_dir),
        "ideal_d6": m1,
        "extreme_d6": m2,
    }
    
    # Key comparisons
    for key in ["final_coverage", "final_discovery", "mean_eta", "mean_latency_ms"]:
        if key in m1 and key in m2:
            results[f"{key}_ideal"] = m1[key]
            results[f"{key}_extreme"] = m2[key]
            results[f"{key}_delta"] = m2[key] - m1[key]
            results[f"{key}_ratio"] = m2[key] / m1[key] if m1[key] != 0 else 0
    
    return results

def main():
    logs_dir = Path("/home/odero/PPO_3_LTE/logs")
    
    # Find seed_70 (ideal_d6) and seed_71 (extreme_d6) runs
    seed_70_runs = sorted(logs_dir.glob("seed_70/run_*"))
    seed_71_runs = sorted(logs_dir.glob("seed_71/run_*"))
    
    if not seed_70_runs or not seed_71_runs:
        print("Waiting for runs to complete...")
        print(f"  seed_70 runs: {len(seed_70_runs)}")
        print(f"  seed_71 runs: {len(seed_71_runs)}")
        return
    
    seed_70_latest = seed_70_runs[-1]
    seed_71_latest = seed_71_runs[-1]
    
    print(f"\n{'='*80}")
    print("IDEAL_D6 vs EXTREME_D6 ANALYSIS")
    print(f"{'='*80}")
    print(f"\nideal_d6 (seed 70): {seed_70_latest}")
    print(f"extreme_d6 (seed 71): {seed_71_latest}")
    
    results = analyze_seed_pair(seed_70_latest, seed_71_latest, "ideal_d6", "extreme_d6")
    
    if results:
        print(f"\n{'METRICS COMPARISON':^80}")
        print(f"{'-'*80}")
        
        m1 = results["ideal_d6"]
        m2 = results["extreme_d6"]
        
        metrics_to_compare = [
            "final_coverage",
            "final_discovery",
            "mean_eta",
            "mean_latency_ms",
            "total_transitions",
        ]
        
        print(f"{'Metric':<30} {'Ideal D6':<20} {'Extreme D6':<20} {'Delta':>15}")
        print(f"{'-'*80}")
        
        for metric in metrics_to_compare:
            if metric in m1 and metric in m2:
                v1 = m1[metric]
                v2 = m2[metric]
                
                if isinstance(v1, float):
                    v1_str = f"{v1:.4f}"
                    v2_str = f"{v2:.4f}"
                    delta_str = f"{v2-v1:+.4f}"
                else:
                    v1_str = str(v1)
                    v2_str = str(v2)
                    delta_str = f"{v2-v1:+}"
                
                print(f"{metric:<30} {v1_str:>20} {v2_str:>20} {delta_str:>15}")
        
        print(f"\n{'KEY FINDINGS':^80}")
        print(f"{'-'*80}")
        
        # LTE impact analysis
        if "mean_eta" in m1 and "mean_eta" in m2:
            eta_ideal = m1["mean_eta"]
            eta_extreme = m2["mean_eta"]
            print(f"LTE Link Quality (mean η):")
            print(f"  Ideal: {eta_ideal:.3f}")
            print(f"  Extreme: {eta_extreme:.3f}")
            print(f"  Degradation: {(eta_ideal - eta_extreme)/eta_ideal*100:.1f}%")
        
        # Discovery rate (real-time constraint)
        if "final_discovery" in m1 and "final_discovery" in m2:
            disc_ideal = m1["final_discovery"]
            disc_extreme = m2["final_discovery"]
            print(f"\nDiscovery Rate (time-critical metric):")
            print(f"  Ideal: {disc_ideal:.4f}")
            print(f"  Extreme: {disc_extreme:.4f}")
            print(f"  Degradation: {(disc_ideal - disc_extreme):.4f} absolute")
        
        # Coverage (survey metric)
        if "final_coverage" in m1 and "final_coverage" in m2:
            cov_ideal = m1["final_coverage"]
            cov_extreme = m2["final_coverage"]
            print(f"\nCoverage Fraction (survey metric):")
            print(f"  Ideal: {cov_ideal:.4f}")
            print(f"  Extreme: {cov_extreme:.4f}")
            print(f"  Degradation: {(cov_ideal - cov_extreme):.4f} absolute")
        
        print(f"\n{'='*80}\n")

if __name__ == "__main__":
    main()
