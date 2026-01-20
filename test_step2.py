"""
Test Script: PIV Analyzer V2 - Step 2 Features
===============================================
Tests the new aerodynamic diagnostics:
- Vorticity calculation
- Backflow probability
- Delta Maps comparison
- Advanced diagnostics dashboard
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from piv_analyzer_v2 import PIVAnalyzerV2

def main():
    CSV_FOLDER = os.path.join(BASE_DIR, "csv")
    
    # Find subfolders
    subfolders = sorted([f.path for f in os.scandir(CSV_FOLDER) if f.is_dir()])
    
    if len(subfolders) < 2:
        print("Need at least 2 datasets for comparison test.")
        return 1
    
    # Use first two datasets for comparison
    folder_a = subfolders[0]  # Config A (e.g., "105221")
    folder_b = subfolders[1]  # Config B (e.g., "104953")
    
    name_a = os.path.basename(folder_a)
    name_b = os.path.basename(folder_b)
    
    print("=" * 70)
    print("TEST: PIV Analyzer V2 - Step 2 Features")
    print("=" * 70)
    print(f"Config A: {name_a}")
    print(f"Config B: {name_b}")
    print("=" * 70)
    
    # Process Config A
    print(f"\n[1/4] Processing Config A ({name_a})...")
    analyzer_a = PIVAnalyzerV2(folder_a, convergence_threshold=0.5, window_size=20)
    analyzer_a.process_data_stream()
    analyzer_a.compute_convergence()
    
    # Process Config B
    print(f"\n[2/4] Processing Config B ({name_b})...")
    analyzer_b = PIVAnalyzerV2(folder_b, convergence_threshold=0.5, window_size=20)
    analyzer_b.process_data_stream()
    analyzer_b.compute_convergence()
    
    # Generate Advanced Diagnostics for A
    print(f"\n[3/4] Generating Advanced Diagnostics for {name_a}...")
    diag_result = analyzer_a.plot_advanced_diagnostics(save_path=f"Diagnostics_{name_a}.png")
    
    print(f"  Most unstable point: X={diag_result['most_unstable_point'][0]:.0f}, Y={diag_result['most_unstable_point'][1]:.0f}")
    print(f"  Max σ(Vx): {diag_result['max_std_vx']:.2f}")
    print(f"  Backflow probability there: {diag_result['backflow_prob_at_point']*100:.1f}%")
    
    # Delta Map Comparison (A - B)
    print(f"\n[4/4] Computing Delta Map ({name_a} - {name_b})...")
    delta_results = analyzer_a.compare_with(analyzer_b)
    
    analyzer_a.plot_delta_map(
        delta_results, 
        save_path=f"DeltaMap_{name_a}_vs_{name_b}.png",
        title=f"Delta Velocity Map ({name_a} - {name_b})"
    )
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST RESULTS")
    print("=" * 70)
    
    # Vorticity stats
    vort_a = analyzer_a.grid_results['Vorticity']
    print(f"Vorticity range (A): [{vort_a.min():.4f}, {vort_a.max():.4f}]")
    
    # Backflow stats
    bf_a = analyzer_a.grid_results['backflow_prob']
    stall_area_pct = (bf_a > 0.8).sum() / bf_a.size * 100
    print(f"Stall zone area (P>80%): {stall_area_pct:.1f}% of grid")
    
    # Delta stats
    delta_vx = delta_results['Delta_Vx']
    print(f"Delta Vx range: [{delta_vx.min():.4f}, {delta_vx.max():.4f}]")
    
    print("\n✅ Step 2 Features Test: PASSED")
    print("=" * 70)
    
    return 0

if __name__ == "__main__":
    exit(main())
