
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from piv_analyzer_v2 import PIVAnalyzerV2
from utils.file_manager import get_output_manager

def run_batch_analysis():
    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_dir = os.path.join(base_dir, "csv")
    
    # Initialize output manager for proper file organization
    output = get_output_manager()
    output.set_project_root(base_dir)
    output_folder = output.create_run_folder()
    print(f"Output folder: {output_folder}")
    
    # Find all subdirectories
    subdirs = [d for d in os.listdir(csv_dir) if os.path.isdir(os.path.join(csv_dir, d))]
    
    results_list = []
    
    print(f"Found {len(subdirs)} subdirectories in {csv_dir}")
    
    for subdir in sorted(subdirs):
        # Parse metadata
        meta = PIVAnalyzerV2.parse_deployment_metadata(subdir)
        if not meta:
            print(f"Skipping {subdir}: Does not match naming convention [A|S][+|-]N")
            continue
            
        print(f"\nProcessing {subdir} (Coating: {meta['coating']}, Position: {meta['axis_position']})...")
        
        # Initialize analyzer for this specific folder
        folder_path = os.path.join(csv_dir, subdir)
        analyzer = PIVAnalyzerV2(folder_path, file_pattern="*.csv")
        
        try:
            # Run processing
            analyzer.process_data_stream()
            
            # Collect stats
            stats = analyzer.stats
            row = {
                'folder': subdir,
                'coating': meta['coating'],
                'axis_position': meta['axis_position'],
                'mean_vx': stats['mean_vx'],
                'mean_vy': stats['mean_vy'],
                'mean_speed': np.sqrt(stats['mean_vx']**2 + stats['mean_vy']**2),
                'TI_percent': stats['TI'],
                'tke': stats['tke'],
                'n_files': stats['n_files']
            }
            results_list.append(row)
            
            # Optional: Save individual dashboard per folder
            # analyzer.plot_dashboard(save_path=f"dashboard_{subdir}.png")
            
        except Exception as e:
            print(f"Error processing {subdir}: {e}")
            
    # Compile results
    if not results_list:
        print("No valid data processed.")
        return
        
    df_results = pd.DataFrame(results_list)
    
    # Sort by coating and position
    df_results = df_results.sort_values(by=['coating', 'axis_position'])
    
    # Save to CSV using output manager
    output_csv = output.get_path("batch_summary_results.csv")
    df_results.to_csv(output_csv, index=False)
    print(f"\nBatch analysis complete. Results saved to {output_csv}")
    
    # Generate Comparison Plots
    plot_comparisons(df_results, output_folder)

def plot_comparisons(df, output_dir):
    """Generate comparison plots (A vs S)."""
    # Separate data by coating
    df_A = df[df['coating'] == 'A'].sort_values('axis_position')
    df_S = df[df['coating'] == 'S'].sort_values('axis_position')
    
    # 1. Mean Speed vs Axis Position
    plt.figure(figsize=(10, 6))
    plt.plot(df_A['axis_position'], df_A['mean_speed'], 'o-', label='Coating A (Alveoles)')
    plt.plot(df_S['axis_position'], df_S['mean_speed'], 's-', label='Coating S (Sans)')
    plt.title("Mean Speed vs Axis Position")
    plt.xlabel("Axis Position")
    plt.ylabel("Mean Speed [px/fr]")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, "comparison_mean_speed.png"))
    plt.close()
    
    # 2. TI vs Axis Position
    plt.figure(figsize=(10, 6))
    plt.plot(df_A['axis_position'], df_A['TI_percent'], 'o-', label='Coating A (Alveoles)')
    plt.plot(df_S['axis_position'], df_S['TI_percent'], 's-', label='Coating S (Sans)')
    plt.title("Turbulence Intensity vs Axis Position")
    plt.xlabel("Axis Position")
    plt.ylabel("TI [%]")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, "comparison_TI.png"))
    plt.close()
    
    print("Comparison plots generated.")

if __name__ == "__main__":
    run_batch_analysis()
