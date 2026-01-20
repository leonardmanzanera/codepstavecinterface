"""
Non-Regression Test: PIV Analyzer V1 vs V2
============================================
Compares output statistics to ensure V2 streaming architecture
produces identical results to V1 (within 4 decimal places).

Also monitors RAM usage during V2 execution.
"""

import os
import sys
import tracemalloc
import time

# Add parent directory to path for imports
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# Import both versions
from piv_analyzer import PIVAnalyzer as PIVAnalyzerV1
from piv_analyzer_v2 import PIVAnalyzerV2

def compare_results(v1_stats, v2_stats, tolerance=1e-4):
    """
    Compare V1 and V2 statistics.
    Returns (passed, report_string).
    """
    keys_to_compare = ['mean_vx', 'mean_vy', 'std_vx', 'std_vy', 'tke', 'TI']
    
    report_lines = []
    all_passed = True
    
    report_lines.append("=" * 70)
    report_lines.append(f"{'METRIC':<15} {'V1':<18} {'V2':<18} {'DIFF':<12} {'STATUS'}")
    report_lines.append("-" * 70)
    
    for key in keys_to_compare:
        v1_val = v1_stats.get(key, 0)
        v2_val = v2_stats.get(key, 0)
        diff = abs(v1_val - v2_val)
        
        # Relative difference for non-zero values
        rel_diff = diff / (abs(v1_val) + 1e-12)
        
        if diff < tolerance or rel_diff < tolerance:
            status = "✅ PASS"
        else:
            status = "❌ FAIL"
            all_passed = False
        
        report_lines.append(f"{key:<15} {v1_val:<18.6f} {v2_val:<18.6f} {diff:<12.2e} {status}")
    
    report_lines.append("=" * 70)
    
    return all_passed, "\n".join(report_lines)

def run_v1_analysis(folder_path):
    """Run V1 analysis and return stats."""
    print("\n[V1] Running legacy PIVAnalyzer...")
    start = time.time()
    
    analyzer = PIVAnalyzerV1(folder_path, convergence_threshold=0.5, window_size=20)
    analyzer.load_data()
    analyzer.compute_global_stats()
    
    elapsed = time.time() - start
    print(f"[V1] Completed in {elapsed:.2f}s")
    
    return analyzer.stats

def run_v2_analysis_with_memory(folder_path):
    """Run V2 analysis with memory tracking."""
    print("\n[V2] Running PIVAnalyzerV2 (Streaming)...")
    
    # Start memory tracking
    tracemalloc.start()
    
    start = time.time()
    memory_samples = []
    
    analyzer = PIVAnalyzerV2(folder_path, convergence_threshold=0.5, window_size=20)
    
    # We'll sample memory at intervals during processing
    # For simplicity, we track before/during/after
    
    current, peak = tracemalloc.get_traced_memory()
    memory_samples.append(('start', current / 1024 / 1024))  # MB
    
    analyzer.process_data_stream()
    
    current, peak = tracemalloc.get_traced_memory()
    memory_samples.append(('end', current / 1024 / 1024))
    memory_samples.append(('peak', peak / 1024 / 1024))
    
    tracemalloc.stop()
    
    elapsed = time.time() - start
    print(f"[V2] Completed in {elapsed:.2f}s")
    
    return analyzer.stats, memory_samples

def main():
    # Use first available dataset
    CSV_FOLDER = os.path.join(BASE_DIR, "csv")
    
    # Find first subfolder with data
    subfolders = sorted([f.path for f in os.scandir(CSV_FOLDER) if f.is_dir()])
    
    if not subfolders:
        print("ERROR: No data subfolders found in csv/")
        return 1
    
    test_folder = subfolders[0]
    folder_name = os.path.basename(test_folder)
    
    print("=" * 70)
    print(f"NON-REGRESSION TEST: PIV Analyzer V1 vs V2")
    print(f"Test Dataset: {folder_name}")
    print("=" * 70)
    
    # Run V1
    v1_stats = run_v1_analysis(test_folder)
    
    # Run V2 with memory monitoring
    v2_stats, memory_samples = run_v2_analysis_with_memory(test_folder)
    
    # Compare results
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS (Tolerance: 1e-4)")
    print("=" * 70)
    
    passed, report = compare_results(v1_stats, v2_stats)
    print(report)
    
    # Memory report
    print("\n" + "=" * 70)
    print("MEMORY USAGE REPORT (V2 Streaming)")
    print("=" * 70)
    
    for label, mem_mb in memory_samples:
        print(f"  {label.upper():<10}: {mem_mb:.2f} MB")
    
    # Check memory stability (peak should not be much higher than end)
    start_mem = memory_samples[0][1]
    end_mem = memory_samples[1][1]
    peak_mem = memory_samples[2][1]
    
    mem_ratio = peak_mem / (end_mem + 1e-6)
    
    if mem_ratio < 2.0:  # Peak should not be more than 2x end usage
        print(f"\n  ✅ Memory stable: Peak/End ratio = {mem_ratio:.2f}x")
    else:
        print(f"\n  ⚠️ Memory spike detected: Peak/End ratio = {mem_ratio:.2f}x")
    
    # Final verdict
    print("\n" + "=" * 70)
    if passed:
        print("🏆 NON-REGRESSION TEST: PASSED")
        print("   V2 produces identical results to V1 (within tolerance).")
    else:
        print("❌ NON-REGRESSION TEST: FAILED")
        print("   V2 results differ from V1. Review required.")
    print("=" * 70)
    
    return 0 if passed else 1

if __name__ == "__main__":
    exit(main())
