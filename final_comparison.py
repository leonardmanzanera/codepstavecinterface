#!/usr/bin/env python3
"""
Delta Map Comparison Script
===========================
Compares AVEC (A) vs SANS (S) coating configurations at matching axis positions.
Generates Delta Maps and comparative reports.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from piv_analyzer_v2 import PIVAnalyzerV2


def compute_backflow_surface(grid_results, threshold=0.8):
    """
    Compute the surface area where backflow probability exceeds threshold.
    Returns the percentage of grid area affected.
    """
    if 'backflow_prob' not in grid_results:
        return 0.0
    
    bf = grid_results['backflow_prob']
    total_cells = np.isfinite(bf).sum()
    if total_cells == 0:
        return 0.0
    
    stall_cells = (bf > threshold).sum()
    return (stall_cells / total_cells) * 100


def run_comparison(position, base_dir, output_dir):
    """
    Run a single A vs S comparison for a given axis position.
    
    Args:
        position: int, the axis position (e.g., -13, -6, 1)
        base_dir: path to the csv folder
        output_dir: path to save results
    """
    # Build folder names
    sign = '+' if position >= 0 else ''
    folder_a = f"A{sign}{position}"
    folder_s = f"S{sign}{position}"
    
    path_a = os.path.join(base_dir, folder_a)
    path_s = os.path.join(base_dir, folder_s)
    
    # Check if both folders exist
    if not os.path.isdir(path_a):
        print(f"  ERROR: Folder {folder_a} not found, skipping.")
        return None
    if not os.path.isdir(path_s):
        print(f"  ERROR: Folder {folder_s} not found, skipping.")
        return None
    
    print(f"\n{'='*60}")
    print(f"  COMPARISON: {folder_a} vs {folder_s}")
    print(f"{'='*60}")
    
    # Initialize analyzers
    analyzer_a = PIVAnalyzerV2(path_a, file_pattern="*.csv")
    analyzer_s = PIVAnalyzerV2(path_s, file_pattern="*.csv")
    
    # Process both
    print(f"\nProcessing {folder_a}...")
    analyzer_a.process_data_stream()
    
    print(f"\nProcessing {folder_s}...")
    analyzer_s.process_data_stream()
    
    # Compute Delta Map (A - S: positive means A has higher velocity)
    print("\nComputing Delta Map...")
    delta_results = analyzer_a.compare_with(analyzer_s, interpolate=True)
    
    # Extract metrics
    tke_a = analyzer_a.stats['tke']
    tke_s = analyzer_s.stats['tke']
    delta_tke = tke_a - tke_s
    delta_tke_pct = (delta_tke / tke_s) * 100 if tke_s != 0 else 0
    
    backflow_a = compute_backflow_surface(analyzer_a.grid_results)
    backflow_s = compute_backflow_surface(analyzer_s.grid_results)
    delta_backflow = backflow_a - backflow_s
    
    # Generate Delta Map visualization
    save_path = os.path.join(output_dir, f"DeltaMap_{folder_a}_vs_{folder_s}.png")
    plot_enhanced_delta_map(delta_results, analyzer_a, analyzer_s, save_path, 
                            title=f"Delta Map: {folder_a} (AVEC) - {folder_s} (SANS)")
    
    # Generate mini-report
    report = generate_mini_report(folder_a, folder_s, position,
                                  tke_a, tke_s, delta_tke, delta_tke_pct,
                                  backflow_a, backflow_s, delta_backflow)
    
    report_path = os.path.join(output_dir, f"Report_{folder_a}_vs_{folder_s}.txt")
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"  Report saved: {report_path}")
    
    return {
        'position': position,
        'folder_a': folder_a,
        'folder_s': folder_s,
        'tke_a': tke_a,
        'tke_s': tke_s,
        'delta_tke': delta_tke,
        'delta_tke_pct': delta_tke_pct,
        'backflow_a': backflow_a,
        'backflow_s': backflow_s,
        'delta_backflow': delta_backflow
    }


def plot_enhanced_delta_map(delta_results, analyzer_a, analyzer_s, save_path, title):
    """
    Generate a 2x2 Delta Map visualization.
    """
    X = delta_results['X']
    Y = delta_results['Y']
    Delta_Vx = delta_results['Delta_Vx']
    Delta_Speed = delta_results['Delta_Speed']
    Delta_TKE = delta_results['Delta_TKE']
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # 1. Delta Vx (Top-Left)
    ax1 = axes[0, 0]
    lim1 = np.nanpercentile(np.abs(Delta_Vx), 98)
    im1 = ax1.pcolormesh(X, Y, Delta_Vx, cmap='RdBu_r', vmin=-lim1, vmax=lim1, shading='auto')
    plt.colorbar(im1, ax=ax1, label='ΔVx [px/fr]')
    ax1.set_title("Delta Vx (A - S)\nPositive = Higher Vx with coating")
    ax1.set_xlabel("X [px]")
    ax1.set_ylabel("Y [px]")
    ax1.set_aspect('equal')
    
    # 2. Delta Speed (Top-Right)
    ax2 = axes[0, 1]
    lim2 = np.nanpercentile(np.abs(Delta_Speed), 98)
    im2 = ax2.pcolormesh(X, Y, Delta_Speed, cmap='PiYG', vmin=-lim2, vmax=lim2, shading='auto')
    plt.colorbar(im2, ax=ax2, label='ΔSpeed [px/fr]')
    ax2.set_title("Delta Speed Magnitude (A - S)")
    ax2.set_xlabel("X [px]")
    ax2.set_aspect('equal')
    
    # 3. Delta TKE (Bottom-Left)
    ax3 = axes[1, 0]
    lim3 = np.nanpercentile(np.abs(Delta_TKE), 98)
    im3 = ax3.pcolormesh(X, Y, Delta_TKE, cmap='coolwarm', vmin=-lim3, vmax=lim3, shading='auto')
    plt.colorbar(im3, ax=ax3, label='ΔTKE [px²/fr²]')
    ax3.set_title("Delta TKE (A - S)\nNegative = Lower turbulence with coating")
    ax3.set_xlabel("X [px]")
    ax3.set_ylabel("Y [px]")
    ax3.set_aspect('equal')
    
    # 4. Backflow Comparison (Bottom-Right)
    ax4 = axes[1, 1]
    bf_a = analyzer_a.grid_results.get('backflow_prob', np.zeros_like(X))
    bf_s = analyzer_s.grid_results.get('backflow_prob', np.zeros_like(X))
    delta_bf = bf_a - bf_s
    
    im4 = ax4.pcolormesh(X, Y, delta_bf * 100, cmap='RdBu_r', vmin=-50, vmax=50, shading='auto')
    plt.colorbar(im4, ax=ax4, label='ΔBackflow [%]')
    ax4.set_title("Delta Backflow Probability (A - S)\nNegative = Less backflow with coating")
    ax4.set_xlabel("X [px]")
    ax4.set_aspect('equal')
    
    # Overlay stall zones contours
    ax4.contour(X, Y, bf_a > 0.8, levels=[0.5], colors='blue', linewidths=1.5, linestyles='-')
    ax4.contour(X, Y, bf_s > 0.8, levels=[0.5], colors='red', linewidths=1.5, linestyles='--')
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"  Delta Map saved: {save_path}")
    plt.close()


def generate_mini_report(folder_a, folder_s, position,
                         tke_a, tke_s, delta_tke, delta_tke_pct,
                         backflow_a, backflow_s, delta_backflow):
    """Generate a text mini-report."""
    report = f"""
================================================================================
                    COMPARATIVE ANALYSIS REPORT
                    {folder_a} (AVEC) vs {folder_s} (SANS)
                    Axis Position: {position} mm
================================================================================

1. TURBULENT KINETIC ENERGY (TKE)
---------------------------------
   Configuration A (AVEC alvéoles):  {tke_a:.4f} px²/fr²
   Configuration S (SANS alvéoles):  {tke_s:.4f} px²/fr²
   
   Delta TKE (A - S):               {delta_tke:+.4f} px²/fr²
   Relative Change:                 {delta_tke_pct:+.2f}%
   
   Interpretation: {"Le revêtement DIMINUE la turbulence." if delta_tke < 0 else "Le revêtement AUGMENTE la turbulence."}

2. SURFACE DE BACKFLOW (Vx < 0, P > 80%)
----------------------------------------
   Configuration A (AVEC alvéoles):  {backflow_a:.2f}% de la grille
   Configuration S (SANS alvéoles):  {backflow_s:.2f}% de la grille
   
   Delta Backflow (A - S):          {delta_backflow:+.2f}%
   
   Interpretation: {"Le revêtement RÉDUIT la zone de décollement." if delta_backflow < 0 else "Le revêtement AUGMENTE la zone de décollement."}

3. CONCLUSION
-------------
   Position {position}mm: {"AMÉLIORATION GLOBALE avec le revêtement alvéolaire." if (delta_tke < 0 and delta_backflow < 0) else "EFFETS MIXTES du revêtement." if (delta_tke < 0 or delta_backflow < 0) else "DÉGRADATION avec le revêtement."}

================================================================================
"""
    return report


def main():
    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_dir = os.path.join(base_dir, "csv")
    output_dir = os.path.join(base_dir, "FINAL_COMPARISON_RESULTS")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Positions to compare (A vs S at same position)
    positions_to_compare = [-13, -6, 1]
    
    all_results = []
    
    for position in positions_to_compare:
        result = run_comparison(position, csv_dir, output_dir)
        if result:
            all_results.append(result)
    
    # Generate summary report
    if all_results:
        summary_path = os.path.join(output_dir, "SUMMARY_ALL_COMPARISONS.txt")
        with open(summary_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("              SYNTHÈSE DES COMPARAISONS A vs S\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"{'Position':<10} {'ΔTKE (%)':<15} {'ΔBackflow (%)':<15} {'Verdict':<30}\n")
            f.write("-" * 70 + "\n")
            for r in all_results:
                verdict = "AMÉLIORATION" if (r['delta_tke'] < 0 and r['delta_backflow'] < 0) else "MIXTE" if (r['delta_tke'] < 0 or r['delta_backflow'] < 0) else "DÉGRADATION"
                f.write(f"{r['position']:<10} {r['delta_tke_pct']:+.2f}%{'':<7} {r['delta_backflow']:+.2f}%{'':<7} {verdict:<30}\n")
            f.write("\n" + "=" * 80 + "\n")
        print(f"\nSummary saved: {summary_path}")
    
    print("\n" + "=" * 60)
    print("  ALL COMPARISONS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
