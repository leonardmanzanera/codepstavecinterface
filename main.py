#!/usr/bin/env python3
"""
PIV Analyzer V3 - Main Entry Point
===================================
Modular architecture for VortexLab PIV analysis.

Usage:
    python main.py <folder_path>
    python main.py csv/A+1 --output-dir results/
    python main.py csv/A+1 csv/S+1 --compare

Features:
    - Streaming data processing (low RAM usage)
    - Welford's algorithm for stable statistics
    - Timestamped output folders
    - Comprehensive visualization suite
"""

import os
import sys
import argparse
from datetime import datetime
from typing import Optional, List

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import modules
from config import (
    DEFAULT_CONVERGENCE_THRESHOLD,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_GRID_RESOLUTION,
    DEFAULT_SPATIAL_FILTER_RATIO,
    DASHBOARD_FILENAME,
    REPORT_FILENAME,
    PHYSICS_PREFIX
)
from utils.file_manager import get_output_manager
from core.streaming import PIVStreamProcessor
from visuals.dashboard import plot_main_dashboard
from visuals.plotting import plot_all_physics
from visuals.delta_maps import compute_delta_fields, plot_delta_map


class PIVAnalyzerV3:
    """
    PIV Analyzer V3 - Main Controller Class.
    
    Orchestrates the entire analysis pipeline:
    1. Create timestamped output folder
    2. Process PIV data via streaming
    3. Generate visualizations
    4. Save technical report
    
    Args:
        folder_path: Path to directory containing CSV files.
        output_dir: Optional base directory for outputs.
        convergence_threshold: Error threshold for convergence detection.
        window_size: Sliding window size for stability analysis.
        grid_resolution: Number of bins per dimension for spatial grid.
        spatial_filter_ratio: Fraction of X-range to keep (filters right edge).
    
    Example:
        analyzer = PIVAnalyzerV3("csv/A+1")
        analyzer.run()
    """
    
    def __init__(
        self,
        folder_path: str,
        output_dir: Optional[str] = None,
        convergence_threshold: float = DEFAULT_CONVERGENCE_THRESHOLD,
        window_size: int = DEFAULT_WINDOW_SIZE,
        grid_resolution: int = DEFAULT_GRID_RESOLUTION,
        spatial_filter_ratio: float = DEFAULT_SPATIAL_FILTER_RATIO
    ):
        self.folder_path = os.path.abspath(folder_path)
        self.folder_name = os.path.basename(self.folder_path)
        
        # Set output directory
        if output_dir is None:
            output_dir = os.path.dirname(self.folder_path)
        
        # Setup output manager - outputs go to results/ folder
        self.output_manager = get_output_manager()
        # Use project root (parent of csv folder) for results/
        project_root = os.path.dirname(os.path.dirname(self.folder_path))
        if os.path.basename(project_root) == '':
            project_root = os.path.dirname(self.folder_path)
        self.output_manager.set_project_root(project_root)
        
        # Create streaming processor
        self.processor = PIVStreamProcessor(
            folder_path=self.folder_path,
            convergence_threshold=convergence_threshold,
            window_size=window_size,
            grid_resolution=grid_resolution,
            spatial_filter_ratio=spatial_filter_ratio
        )
        
        # Store parameters for report
        self.convergence_threshold = convergence_threshold
        self.window_size = window_size
        
    def run(self) -> str:
        """
        Execute complete PIV analysis pipeline.
        
        Returns:
            Path to the output folder containing all results.
        """
        print(f"\n{'='*60}")
        print(f"PIV Analyzer V3 - Starting Analysis")
        print(f"{'='*60}")
        print(f"Source: {self.folder_path}")
        
        # Create timestamped output folder
        output_folder = self.output_manager.create_run_folder()
        print(f"Output: {output_folder}\n")
        
        # Process data
        self.processor.process_data_stream()
        
        # Compute convergence
        self.processor.compute_convergence()
        
        # Generate visualizations
        self._generate_visualizations()
        
        # Generate report
        self._generate_report()
        
        print(f"\n{'='*60}")
        print(f"Analysis Complete!")
        print(f"Results saved to: {output_folder}")
        print(f"{'='*60}\n")
        
        return output_folder
    
    def _generate_visualizations(self) -> None:
        """Generate all visualization outputs."""
        print("\nGenerating visualizations...")
        
        # Main dashboard
        dashboard_path = self.output_manager.get_path(
            f"Dashboard_{self.folder_name}.png"
        )
        plot_main_dashboard(
            stats=self.processor.stats,
            convergence_results=self.processor.convergence_results,
            grid_results=self.processor.grid_results,
            save_path=dashboard_path,
            title_suffix=self.folder_name,
            convergence_threshold=self.convergence_threshold,
            window_size=self.window_size
        )
        
        # Extended physics plots
        physics_prefix = self.output_manager.get_path(
            f"{PHYSICS_PREFIX}_{self.folder_name}"
        )
        plot_all_physics(
            grid_results=self.processor.grid_results,
            output_prefix=physics_prefix
        )
    
    def _generate_report(self) -> None:
        """Generate technical report."""
        report_path = self.output_manager.get_path(
            f"Report_{self.folder_name}.txt"
        )
        
        stats = self.processor.stats
        conv = self.processor.convergence_results
        
        lines = [
            "=" * 60,
            "PIV ANALYSIS REPORT V3",
            "=" * 60,
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Source: {self.folder_path}",
            "",
            "-" * 40,
            "GLOBAL STATISTICS",
            "-" * 40,
            f"Mean Vx:     {stats['mean_vx']:.4f} px/fr",
            f"Mean Vy:     {stats['mean_vy']:.4f} px/fr",
            f"Std Vx:      {stats['std_vx']:.4f} px/fr",
            f"Std Vy:      {stats['std_vy']:.4f} px/fr",
            f"TKE (2D):    {stats['tke']:.4f} px²/fr²",
            f"TI:          {stats['TI']:.2f} %",
            "",
            "-" * 40,
            "CONVERGENCE ANALYSIS",
            "-" * 40,
            f"Files Processed:   {stats['n_files']}",
            f"Total Data Points: {stats['n_points']:,}",
            f"Converged At:      {conv.get('converged_at', 'N/A')} images",
            "",
            "=" * 60,
        ]
        
        with open(report_path, 'w') as f:
            f.write('\n'.join(lines))
        
        print(f"Report saved to {report_path}")
    
    @property
    def stats(self):
        """Access processor statistics."""
        return self.processor.stats
    
    @property
    def grid_results(self):
        """Access grid-based spatial results."""
        return self.processor.grid_results


def compare_analyses(
    analyzer_a: PIVAnalyzerV3,
    analyzer_b: PIVAnalyzerV3,
    output_dir: Optional[str] = None
) -> str:
    """
    Compare two PIV analyses and generate delta maps.
    
    Args:
        analyzer_a: First analyzer (e.g., WITH coating).
        analyzer_b: Second analyzer (e.g., WITHOUT coating).
        output_dir: Output directory for comparison results.
        
    Returns:
        Path to the saved delta map.
    """
    if output_dir is None:
        output_dir = analyzer_a.output_manager.get_output_folder()
    
    # Compute delta fields
    delta = compute_delta_fields(
        analyzer_a.processor.grid_results,
        analyzer_b.processor.grid_results
    )
    
    # Generate delta map
    name_a = analyzer_a.folder_name
    name_b = analyzer_b.folder_name
    save_path = os.path.join(output_dir, f"DeltaMap_{name_a}_vs_{name_b}.png")
    
    plot_delta_map(
        delta,
        save_path=save_path,
        title=f"Delta Map: {name_a} - {name_b}"
    )
    
    return save_path


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="PIV Analyzer V3 - VortexLab Data Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py csv/A+1
    python main.py csv/A+1 --output-dir results/
    python main.py csv/A+1 csv/S+1 --compare
        """
    )
    
    parser.add_argument(
        "folders",
        nargs="+",
        help="Path(s) to folder(s) containing CSV files"
    )
    parser.add_argument(
        "--output-dir", "-o",
        help="Base output directory (default: same as input)"
    )
    parser.add_argument(
        "--compare", "-c",
        action="store_true",
        help="Compare two folders and generate delta map"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=DEFAULT_CONVERGENCE_THRESHOLD,
        help=f"Convergence threshold %% (default: {DEFAULT_CONVERGENCE_THRESHOLD})"
    )
    parser.add_argument(
        "--window", "-w",
        type=int,
        default=DEFAULT_WINDOW_SIZE,
        help=f"Sliding window size (default: {DEFAULT_WINDOW_SIZE})"
    )
    parser.add_argument(
        "--grid", "-g",
        type=int,
        default=DEFAULT_GRID_RESOLUTION,
        help=f"Grid resolution (default: {DEFAULT_GRID_RESOLUTION})"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    for folder in args.folders:
        if not os.path.isdir(folder):
            print(f"Error: {folder} is not a valid directory")
            sys.exit(1)
    
    # Run analysis
    analyzers = []
    for folder in args.folders:
        analyzer = PIVAnalyzerV3(
            folder_path=folder,
            output_dir=args.output_dir,
            convergence_threshold=args.threshold,
            window_size=args.window,
            grid_resolution=args.grid
        )
        analyzer.run()
        analyzers.append(analyzer)
        
        # Reset output manager for next folder
        get_output_manager().reset()
    
    # Compare if requested
    if args.compare and len(analyzers) >= 2:
        print("\nGenerating comparison delta map...")
        compare_analyses(analyzers[0], analyzers[1])
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
