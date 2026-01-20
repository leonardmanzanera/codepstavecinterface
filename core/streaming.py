"""
PIV Analyzer V3 - Streaming Processor
=====================================
Core streaming engine for processing PIV data files incrementally.

Implements the Load → Process → Discard pattern for low RAM usage.
Each CSV file is read, processed, and immediately discarded after
updating the accumulators.

Classes:
    PIVStreamProcessor: Main streaming data processor.
"""

import os
import glob
import time
import re
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple

from .accumulators import WelfordAccumulator, GridAccumulator


class PIVStreamProcessor:
    """
    Streaming PIV data processor with incremental statistics.
    
    Processes CSV files one by one, updating accumulators without
    storing the full dataset in memory.
    
    Args:
        folder_path: Path to directory containing CSV files.
        file_pattern: Glob pattern to match files (default: "*.csv").
        convergence_threshold: Threshold for convergence error in % (default: 0.5).
        window_size: Number of frames for sliding window convergence (default: 20).
        grid_resolution: Number of bins per dimension for spatial grid (default: 100).
        spatial_filter_ratio: Keep only left X% of spatial data (default: 0.8).
    
    Example:
        processor = PIVStreamProcessor("path/to/csv/folder")
        processor.process_data_stream()
        print(processor.stats)
    """
    
    def __init__(
        self,
        folder_path: str,
        file_pattern: str = "*.csv",
        convergence_threshold: float = 0.5,
        window_size: int = 20,
        grid_resolution: int = 100,
        spatial_filter_ratio: float = 0.8
    ):
        self.folder_path = folder_path
        self.file_pattern = file_pattern
        self.convergence_threshold = convergence_threshold
        self.window_size = window_size
        self.grid_resolution = grid_resolution
        self.spatial_filter_ratio = spatial_filter_ratio
        
        # Accumulators (initialized during processing)
        self.acc_vx = WelfordAccumulator()
        self.acc_vy = WelfordAccumulator()
        self.grid_accumulator: Optional[GridAccumulator] = None
        
        # Convergence history (per-image stats)
        self.history: List[Dict[str, Any]] = []
        
        # Final results
        self.stats: Dict[str, Any] = {}
        self.convergence_results: Dict[str, Any] = {}
        self.grid_results: Dict[str, np.ndarray] = {}
        self.n_files_processed: int = 0
        
        # Metadata extracted from folder name
        self.metadata = self.parse_deployment_metadata(os.path.basename(folder_path))
    
    @staticmethod
    def parse_deployment_metadata(folder_name: str) -> Optional[Dict[str, Any]]:
        """
        Parse folder name to extract deployment metadata.
        
        Expected format: [A|S][+|-][number] (e.g., 'A+1', 'S-6')
        
        Args:
            folder_name: Name of the data folder.
            
        Returns:
            dict with 'coating' ('A' or 'S') and 'axis_position' (int),
            or None if format doesn't match.
        """
        match = re.match(r"^([AS])([+-]\d+)$", folder_name)
        if match:
            return {
                'coating': match.group(1),
                'axis_position': int(match.group(2))
            }
        return None
    
    def _initialize_grid_from_file(self, file_path: str) -> pd.DataFrame:
        """
        Read the first file to determine spatial bounds and initialize grid.
        
        Args:
            file_path: Path to the first CSV file.
            
        Returns:
            DataFrame of the first file (to avoid re-reading).
            
        Raises:
            RuntimeError: If file cannot be read or is empty.
        """
        try:
            df = pd.read_csv(file_path, sep=';', skiprows=1, header=None)
            df.columns = ['x', 'y', 'vx', 'vy']
            df = df.dropna()
            
            if df.empty:
                raise ValueError("First file is empty after cleaning.")
            
            # Determine bounds
            x_min, x_max = df['x'].min(), df['x'].max()
            y_min, y_max = df['y'].min(), df['y'].max()
            
            # Apply spatial filter to define grid extent
            x_limit = x_min + self.spatial_filter_ratio * (x_max - x_min)
            
            # Create grid edges
            x_edges = np.linspace(x_min, x_limit, self.grid_resolution + 1)
            y_edges = np.linspace(y_min, y_max, self.grid_resolution + 1)
            
            self.grid_accumulator = GridAccumulator(x_edges, y_edges)
            print(f"  Grid initialized: X=[{x_min:.1f}, {x_limit:.1f}], Y=[{y_min:.1f}, {y_max:.1f}]")
            
            return df
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize grid from {file_path}: {e}")
    
    def _process_single_file(
        self,
        file_path: str,
        image_index: int,
        first_df: Optional[pd.DataFrame] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Process a single CSV file and update accumulators.
        
        Args:
            file_path: Path to CSV file.
            image_index: 1-indexed image number.
            first_df: Pre-loaded DataFrame (for first file optimization).
            
        Returns:
            dict with per-frame statistics, or None if file failed.
        """
        try:
            if first_df is not None:
                df = first_df
            else:
                df = pd.read_csv(file_path, sep=';', skiprows=1, header=None)
                df.columns = ['x', 'y', 'vx', 'vy']
            
            # Clean
            df = df.dropna()
            if df.empty:
                return None
            
            # Spatial filter
            x_min, x_max = df['x'].min(), df['x'].max()
            limit_x = x_min + self.spatial_filter_ratio * (x_max - x_min)
            df = df[df['x'] <= limit_x]
            
            if df.empty:
                return None
            
            # Sign inversion (legacy consistency)
            vx = -df['vx'].values.astype(float)
            vy = -df['vy'].values.astype(float)
            x = df['x'].values
            y = df['y'].values
            
            # Update global accumulators
            self.acc_vx.update_batch(vx)
            self.acc_vy.update_batch(vy)
            
            # Update grid accumulator
            if self.grid_accumulator is not None:
                self.grid_accumulator.update(x, y, vx, vy)
            
            # Record cumulative stats for convergence tracking
            frame_stats = {
                'n': image_index,
                'cum_mean_vx': self.acc_vx.mean,
                'cum_mean_vy': self.acc_vy.mean,
                'cum_std_vx': self.acc_vx.std,
                'cum_std_vy': self.acc_vy.std,
                'cum_count': self.acc_vx.n
            }
            
            return frame_stats
            
        except Exception as e:
            print(f"  Warning: Failed to process {os.path.basename(file_path)}: {e}")
            return None
    
    def process_data_stream(self) -> None:
        """
        Main processing loop: iterate through all files, updating accumulators.
        
        Replaces the old load_data() + compute_* pattern from V1/V2.
        After processing, stats, grid_results, and history are populated.
        """
        file_list = sorted(glob.glob(os.path.join(self.folder_path, self.file_pattern)))
        if not file_list:
            raise FileNotFoundError(
                f"No files found in {self.folder_path} with pattern {self.file_pattern}"
            )
        
        print(f"Processing {len(file_list)} files from {self.folder_path}...")
        start_time = time.time()
        
        # Initialize grid from first file
        first_df = self._initialize_grid_from_file(file_list[0])
        
        # Process all files
        for i, file_path in enumerate(file_list):
            image_index = i + 1
            
            # Use pre-loaded first file
            if i == 0:
                frame_stats = self._process_single_file(file_path, image_index, first_df=first_df)
            else:
                frame_stats = self._process_single_file(file_path, image_index)
            
            if frame_stats is not None:
                self.history.append(frame_stats)
                self.n_files_processed += 1
            
            # Progress indicator
            if (i + 1) % 100 == 0 or (i + 1) == len(file_list):
                print(f"  Processed {i + 1}/{len(file_list)} files...")
        
        elapsed = time.time() - start_time
        print(f"Stream processing completed in {elapsed:.2f}s. Valid frames: {self.n_files_processed}")
        
        # Finalize stats
        self._finalize_stats()
        
    def _finalize_stats(self) -> None:
        """Compute final global statistics from accumulators."""
        if self.acc_vx.n == 0:
            raise ValueError("No valid data points processed.")
        
        mean_vx = self.acc_vx.mean
        mean_vy = self.acc_vy.mean
        std_vx = self.acc_vx.std
        std_vy = self.acc_vy.std
        
        U_mean = np.sqrt(mean_vx**2 + mean_vy**2)
        
        # TKE (2D approximation with isotropy assumption)
        k_2d_approx = 0.75 * (std_vx**2 + std_vy**2)
        
        # Turbulence Intensity
        TI = (np.sqrt((2/3) * k_2d_approx) / (U_mean + 1e-12)) * 100
        
        self.stats = {
            'mean_vx': mean_vx,
            'mean_vy': mean_vy,
            'std_vx': std_vx,
            'std_vy': std_vy,
            'tke': k_2d_approx,
            'TI': TI,
            'n_files': self.n_files_processed,
            'n_points': self.acc_vx.n
        }
        
        # Finalize grid
        if self.grid_accumulator is not None:
            self.grid_results = self.grid_accumulator.finalize()
            
            # Compute derived fields
            self._compute_derived_grid_fields()
    
    def _compute_derived_grid_fields(self) -> None:
        """Compute TKE and Vorticity from grid results."""
        Vx = self.grid_results['Vx']
        Vy = self.grid_results['Vy']
        Vx_std = self.grid_results['Vx_std']
        Vy_std = self.grid_results['Vy_std']
        X = self.grid_results['X']
        Y = self.grid_results['Y']
        
        # TKE per cell (2D approximation)
        self.grid_results['TKE'] = 0.75 * (Vx_std**2 + Vy_std**2)
        
        # Vorticity (curl of velocity field)
        # ωz = ∂Vy/∂x - ∂Vx/∂y
        dy = Y[1, 0] - Y[0, 0] if Y.shape[0] > 1 else 1.0
        dx = X[0, 1] - X[0, 0] if X.shape[1] > 1 else 1.0
        
        # np.gradient returns (dF/dy, dF/dx) for 2D array
        dVx_dy, dVx_dx = np.gradient(Vx, dy, dx)
        dVy_dy, dVy_dx = np.gradient(Vy, dy, dx)
        
        self.grid_results['Vorticity'] = dVy_dx - dVx_dy
    
    def compute_convergence(self) -> Dict[str, Any]:
        """
        Analyze convergence from stored history.
        
        Uses sliding window criterion on relative error to determine
        when the statistics have stabilized.
        
        Returns:
            dict with convergence metrics including 'converged_at' index.
        """
        if not self.history:
            raise RuntimeError("No history data. Run process_data_stream() first.")
        
        # Extract arrays from history
        n_images = np.array([h['n'] for h in self.history])
        cum_mean_vx = np.array([h['cum_mean_vx'] for h in self.history])
        cum_mean_vy = np.array([h['cum_mean_vy'] for h in self.history])
        cum_std_vx = np.array([h['cum_std_vx'] for h in self.history])
        cum_std_vy = np.array([h['cum_std_vy'] for h in self.history])
        
        # Compute derived quantities
        cum_U = np.sqrt(cum_mean_vx**2 + cum_mean_vy**2)
        cum_k = 0.75 * (cum_std_vx**2 + cum_std_vy**2)
        cum_TI = (np.sqrt((2/3) * cum_k) / (cum_U + 1e-12)) * 100
        
        # Relative error vs final value
        final_vx = cum_mean_vx[-1]
        rel_error = np.abs((cum_mean_vx - final_vx) / (np.abs(final_vx) + 1e-12)) * 100
        
        # Sliding window maximum error
        rolling_max_error = np.full_like(rel_error, np.nan)
        for i in range(self.window_size - 1, len(rel_error)):
            rolling_max_error[i] = np.max(rel_error[i - self.window_size + 1:i + 1])
        
        # Find convergence point
        converged_indices = np.where(rolling_max_error < self.convergence_threshold)[0]
        convergence_idx = int(n_images[converged_indices[0]]) if len(converged_indices) > 0 else None
        
        self.convergence_results = {
            'n_images': n_images,
            'mean_vx': cum_mean_vx,
            'mean_vy': cum_mean_vy,
            'std_vx': cum_std_vx,
            'tke': cum_k,
            'ti': cum_TI,
            'rel_error': rel_error,
            'rolling_error': rolling_max_error,
            'converged_at': convergence_idx
        }
        
        return self.convergence_results
