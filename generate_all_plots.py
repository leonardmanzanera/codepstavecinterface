"""
Generate Individual Plots for Each Measurement
===============================================
Generates 5 visualizations per measurement folder (9 measurements = 45 images):
1. Dashboard (convergence + TKE + vorticity)
2. Streamlines
3. Vectors (quiver plot)
4. Velocity profiles
5. Backflow probability map
"""

import os
import glob
from piv_analyzer_v2 import PIVAnalyzerV2
from utils.file_manager import get_output_manager


def generate_all_plots():
    """Generate 5 plots for each of the 9 measurement folders."""
    
    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_dir = os.path.join(base_dir, "csv")
    
    # Initialize output manager
    output = get_output_manager()
    output.set_project_root(base_dir)
    output_folder = output.create_run_folder()
    print(f"Output folder: {output_folder}")
    
    # Find all subdirectories matching [A|S][+|-]N pattern
    subdirs = [d for d in os.listdir(csv_dir) if os.path.isdir(os.path.join(csv_dir, d))]
    valid_subdirs = []
    
    for subdir in sorted(subdirs):
        meta = PIVAnalyzerV2.parse_deployment_metadata(subdir)
        if meta:
            valid_subdirs.append((subdir, meta))
    
    print(f"Found {len(valid_subdirs)} valid measurement folders.")
    print("=" * 60)
    
    # Process each folder
    for i, (subdir, meta) in enumerate(valid_subdirs):
        print(f"\n[{i+1}/{len(valid_subdirs)}] Processing {subdir} (Coating: {meta['coating']}, Position: {meta['axis_position']})...")
        
        folder_path = os.path.join(csv_dir, subdir)
        analyzer = PIVAnalyzerV2(folder_path, file_pattern="*.csv")
        
        try:
            # Run analysis
            analyzer.process_data_stream()
            analyzer.compute_convergence()
            
            # Create subfolder for this measurement
            measurement_folder = os.path.join(output_folder, subdir)
            os.makedirs(measurement_folder, exist_ok=True)
            
            # Generate 5 plots
            print(f"  Generating plots...")
            
            # 1. Dashboard
            dashboard_path = os.path.join(measurement_folder, f"{subdir}_dashboard.png")
            analyzer.plot_dashboard(save_path=dashboard_path)
            print(f"    ✓ Dashboard saved")
            
            # 2-5. Extended physics plots (streamlines, vectors, profiles, backflow)
            physics_prefix = os.path.join(measurement_folder, subdir)
            analyzer.plot_extended_physics(save_prefix=physics_prefix)
            print(f"    ✓ Streamlines, Vectors, Profiles, Backflow saved")
            
        except Exception as e:
            print(f"  ✗ Error processing {subdir}: {e}")
            continue
    
    print("\n" + "=" * 60)
    print(f"All plots generated! Check: {output_folder}")
    
    # Summary
    total_images = len(valid_subdirs) * 5
    print(f"Total images generated: {total_images}")
    

if __name__ == "__main__":
    generate_all_plots()
