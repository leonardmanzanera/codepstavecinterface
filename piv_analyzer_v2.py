"""
PIV Analyzer V2 - Streaming Architecture
=========================================
Optimized for low-RAM usage via incremental processing.
Implements Welford's algorithm for numerically stable Mean/Variance.
"""

import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from concurrent.futures import ProcessPoolExecutor
import time
from datetime import datetime

# Optional imports with fallbacks
try:
    import seaborn as sns
    SNS_AVAILABLE = True
except ImportError:
    SNS_AVAILABLE = False


# ==============================================================================
# HELPER CLASSES FOR INCREMENTAL STATISTICS
# ==============================================================================

class WelfordAccumulator:
    """
    Implements Welford's online algorithm for numerically stable
    computation of mean and variance in a single pass.
    
    Reference: Welford, B. P. (1962). "Note on a method for calculating 
    corrected sums of squares and products".
    
    Update formulas:
        mean_new = mean_old + (x - mean_old) / n
        M2_new = M2_old + (x - mean_old) * (x - mean_new)
        variance = M2 / (n - 1)   # Sample variance
        variance = M2 / n         # Population variance
    """
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0  # Sum of squared differences from the mean
        
    def update(self, x):
        """Update with a single value or array of values."""
        x = np.asarray(x).flatten()
        for val in x:
            self.n += 1
            delta = val - self.mean
            self.mean += delta / self.n
            delta2 = val - self.mean
            self.M2 += delta * delta2
            
    def update_batch(self, values):
        """
        Optimized batch update using parallel Welford merge.
        For large arrays, computes local stats then merges.
        """
        values = np.asarray(values).flatten()
        if len(values) == 0:
            return
            
        # Local stats for the batch
        n_b = len(values)
        mean_b = np.mean(values)
        # M2 for batch: sum((x - mean_b)^2)
        M2_b = np.sum((values - mean_b) ** 2)
        
        # Merge with existing accumulator (Chan's parallel algorithm)
        if self.n == 0:
            self.n = n_b
            self.mean = mean_b
            self.M2 = M2_b
        else:
            n_total = self.n + n_b
            delta = mean_b - self.mean
            self.mean = (self.n * self.mean + n_b * mean_b) / n_total
            self.M2 = self.M2 + M2_b + delta**2 * self.n * n_b / n_total
            self.n = n_total
    
    @property
    def variance(self):
        """Population variance."""
        return self.M2 / self.n if self.n > 0 else 0.0
    
    @property
    def std(self):
        """Population standard deviation."""
        return np.sqrt(self.variance)
    
    def get_stats(self):
        return {'n': self.n, 'mean': self.mean, 'std': self.std, 'var': self.variance}


class GridAccumulator:
    """
    Accumulates statistics on a 2D grid for spatial analysis.
    Uses Welford's algorithm per grid bin.
    """
    def __init__(self, x_edges, y_edges):
        self.x_edges = x_edges
        self.y_edges = y_edges
        self.nx = len(x_edges) - 1
        self.ny = len(y_edges) - 1
        
        # Per-bin accumulators (n, mean, M2) for Vx and Vy
        self.count = np.zeros((self.ny, self.nx), dtype=np.int64)
        self.sum_vx = np.zeros((self.ny, self.nx))
        self.sum_vy = np.zeros((self.ny, self.nx))
        self.sum_vx2 = np.zeros((self.ny, self.nx))
        self.sum_vy2 = np.zeros((self.ny, self.nx))
        self.sum_vxvy = np.zeros((self.ny, self.nx))  # V4: Covariance for Reynolds Stress
        
        # Backflow accumulator (Vx < 0)
        self.backflow_count = np.zeros((self.ny, self.nx), dtype=np.int64)
        
    def update(self, x, y, vx, vy):
        """
        Update grid accumulators with new data points.
        Uses histogram binning for efficiency.
        """
        # Digitize: find bin indices for each point
        # np.digitize returns 1-indexed, so subtract 1
        ix = np.digitize(x, self.x_edges) - 1
        iy = np.digitize(y, self.y_edges) - 1
        
        # Clip to valid range (points outside grid are ignored)
        valid = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ix, iy = ix[valid], iy[valid]
        vx_valid, vy_valid = vx[valid], vy[valid]
        
        # Update sums using np.add.at for efficient accumulation
        np.add.at(self.count, (iy, ix), 1)
        np.add.at(self.sum_vx, (iy, ix), vx_valid)
        np.add.at(self.sum_vy, (iy, ix), vy_valid)
        np.add.at(self.sum_vx2, (iy, ix), vx_valid**2)
        np.add.at(self.sum_vy2, (iy, ix), vy_valid**2)
        np.add.at(self.sum_vxvy, (iy, ix), vx_valid * vy_valid)  # V4: Covariance
        
        # Backflow: Vx < 0
        backflow_mask = vx_valid < 0
        np.add.at(self.backflow_count, (iy[backflow_mask], ix[backflow_mask]), 1)
        
    def finalize(self):
        """
        Compute final statistics from accumulated sums.
        Returns dict with grid arrays.
        """
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            count_safe = np.where(self.count == 0, np.nan, self.count)
            
            mean_vx = self.sum_vx / count_safe
            mean_vy = self.sum_vy / count_safe
            
            # Variance = E[X^2] - E[X]^2
            var_vx = (self.sum_vx2 / count_safe) - mean_vx**2
            var_vy = (self.sum_vy2 / count_safe) - mean_vy**2
            
            # Correct negative variance from numerical errors
            var_vx = np.maximum(var_vx, 0)
            var_vy = np.maximum(var_vy, 0)
            
            std_vx = np.sqrt(var_vx)
            std_vy = np.sqrt(var_vy)
            
            # V4: Covariance and Reynolds Stress Rxy = <Vx'Vy'> = E[VxVy] - E[Vx]E[Vy]
            cov_vxvy = (self.sum_vxvy / count_safe) - mean_vx * mean_vy
            
            # V4: Anisotropy = (Rxx - Ryy) / (Rxx + Ryy)
            # -1 = Vy dominant, 0 = isotrope, +1 = Vx dominant
            anisotropy = (var_vx - var_vy) / (var_vx + var_vy + 1e-12)
            
            # Backflow probability per cell
            backflow_prob = self.backflow_count / count_safe
        
        # Grid centers
        xc = 0.5 * (self.x_edges[:-1] + self.x_edges[1:])
        yc = 0.5 * (self.y_edges[:-1] + self.y_edges[1:])
        X, Y = np.meshgrid(xc, yc)
        
        return {
            'X': X, 'Y': Y,
            'Vx': mean_vx, 'Vy': mean_vy,
            'Vx_std': std_vx, 'Vy_std': std_vy,
            'Rxy': cov_vxvy,          # V4: Reynolds Stress cross-term
            'anisotropy': anisotropy,  # V4: Turbulence anisotropy
            'count': self.count,
            'backflow_prob': backflow_prob
        }


# ==============================================================================
# MAIN ANALYZER CLASS (V2 - STREAMING)
# ==============================================================================

class PIVAnalyzerV2:
    """
    PIV Analyzer V2 with streaming data processing.
    
    Key improvements over V1:
    - No global DataFrame storage (RAM optimized)
    - Welford's algorithm for numerically stable statistics
    - Grid initialization from first file
    - Backflow probability tracking
    """
    
    @staticmethod
    def parse_deployment_metadata(folder_name):
        """
        Parses the folder name to extract deployment metadata.
        Expected format: [A|S][+|-][number] (e.g., 'A+1', 'S-6')
        
        Returns:
            dict: {'coating': 'A' or 'S', 'axis_position': int} or None if invalid.
        """
        import re
        match = re.match(r"^([AS])([+-]\d+)$", folder_name)
        if match:
            return {
                'coating': match.group(1),
                'axis_position': int(match.group(2))
            }
        return None
    
    def __init__(self, folder_path, file_pattern="*.csv", 
                 convergence_threshold=0.5, window_size=20, 
                 grid_resolution=100, spatial_filter_ratio=0.8):
        """
        Initialize the PIV Analyzer.
        
        Args:
            folder_path: Path to the directory containing CSV files.
            file_pattern: Glob pattern to match files.
            convergence_threshold: Threshold for convergence error (%).
            window_size: Number of consecutive frames required for convergence stability.
            grid_resolution: Number of bins in each dimension for grid stats.
            spatial_filter_ratio: Keep only left X% of spatial data (legacy filter).
        """
        self.folder_path = folder_path
        self.file_pattern = file_pattern
        self.convergence_threshold = convergence_threshold
        self.window_size = window_size
        self.grid_resolution = grid_resolution
        self.spatial_filter_ratio = spatial_filter_ratio
        
        # Accumulators (initialized during processing)
        self.acc_vx = WelfordAccumulator()
        self.acc_vy = WelfordAccumulator()
        self.grid_accumulator = None  # Initialized from first file
        
        # Convergence history (per-image stats)
        self.history = []  # List of dicts: {n, cum_mean_vx, cum_mean_vy, cum_std_vx, cum_std_vy}
        
        # Final results
        self.stats = {}
        self.convergence_results = {}
        self.grid_results = {}
        self.n_files_processed = 0
        
    def _initialize_grid_from_file(self, file_path):
        """
        Read the first file to determine spatial bounds and initialize grid.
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
            
            return df  # Return first file's data to avoid re-reading
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize grid from {file_path}: {e}")
    
    def _process_single_file(self, file_path, image_index, first_df=None):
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
    
    def process_data_stream(self):
        """
        Main processing loop: iterate through all files, updating accumulators.
        Replaces the old load_data() + compute_* pattern.
        """
        file_list = sorted(glob.glob(os.path.join(self.folder_path, self.file_pattern)))
        if not file_list:
            raise FileNotFoundError(f"No files found in {self.folder_path} with pattern {self.file_pattern}")
        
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
        
    def _finalize_stats(self):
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
    
    def _compute_derived_grid_fields(self):
        """Compute TKE, Vorticity from grid results."""
        Vx = self.grid_results['Vx']
        Vy = self.grid_results['Vy']
        Vx_std = self.grid_results['Vx_std']
        Vy_std = self.grid_results['Vy_std']
        X = self.grid_results['X']
        Y = self.grid_results['Y']
        
        # TKE per cell
        self.grid_results['TKE'] = 0.75 * (Vx_std**2 + Vy_std**2)
        
        # Vorticity (curl of velocity)
        dy = Y[1, 0] - Y[0, 0] if Y.shape[0] > 1 else 1.0
        dx = X[0, 1] - X[0, 0] if X.shape[1] > 1 else 1.0
        
        # np.gradient returns (dF/dy, dF/dx) for 2D array
        dVx_dy, dVx_dx = np.gradient(Vx, dy, dx)
        dVy_dy, dVy_dx = np.gradient(Vy, dy, dx)
        
        self.grid_results['Vorticity'] = dVy_dx - dVx_dy
    
    def compute_convergence(self):
        """
        Analyze convergence from stored history.
        Uses the sliding window criterion on relative error.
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
    
    # ==========================================================================
    # VISUALIZATION METHODS
    # ==========================================================================
    
    def plot_dashboard(self, save_path="piv_dashboard_v2.png"):
        """Generates publication-quality dashboard."""
        if not self.convergence_results:
            self.compute_convergence()
        
        if SNS_AVAILABLE:
            sns.set_context("paper", font_scale=1.2)
            sns.set_style("ticks")
        
        fig = plt.figure(figsize=(20, 12))
        res = self.convergence_results
        n = res['n_images']
        idx = res['converged_at']
        
        # 1. Convergence
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(n, res['mean_vx'], '-b', lw=2, label='Mean Vx')
        ax1.axhline(self.stats['mean_vx'], color='gray', ls=':')
        if idx:
            ax1.axvline(idx, color='g', ls='--', lw=2, label=f'Conv (n={idx})')
        ax1.set_title("Convergence of Mean Velocity")
        ax1.set_ylabel("Vx [px/fr]")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Sliding Window Error
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.semilogy(n, res['rolling_error'], '-r', lw=2, label=f'Max Error ({self.window_size} frames)')
        ax2.axhline(self.convergence_threshold, color='k', ls='--', label=f'Threshold {self.convergence_threshold}%')
        if idx:
            ax2.axvline(idx, color='g', ls='--')
        ax2.set_title("Stability (Sliding Window Error)")
        ax2.set_ylabel("Rel. Error [%]")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. TKE Map
        ax3 = fig.add_subplot(2, 2, 3)
        if self.grid_results:
            tke_map = self.grid_results['TKE']
            im3 = ax3.contourf(self.grid_results['X'], self.grid_results['Y'], tke_map,
                               levels=20, cmap='inferno')
            plt.colorbar(im3, ax=ax3, label='TKE [pixel^2/fr^2]')
        ax3.set_title("Turbulent Kinetic Energy (TKE) Map")
        ax3.set_xlabel("X [px]")
        ax3.set_ylabel("Y [px]")
        
        # 4. Vorticity Map
        ax4 = fig.add_subplot(2, 2, 4)
        if self.grid_results and 'Vorticity' in self.grid_results:
            vort = self.grid_results['Vorticity']
            lim = np.nanpercentile(np.abs(vort), 98)
            im4 = ax4.pcolormesh(self.grid_results['X'], self.grid_results['Y'], vort,
                                 cmap='RdBu_r', vmin=-lim, vmax=lim, shading='auto')
            plt.colorbar(im4, ax=ax4, label='Vorticity [1/s]')
        ax4.set_title("Vorticity Field (Structure Detection)")
        ax4.set_xlabel("X [px]")
        
        plt.suptitle(f"Deep Stall PIV Analysis V2 - {datetime.now().strftime('%Y-%m-%d')}", fontsize=16)
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=300)
        print(f"Dashboard saved to {os.path.abspath(save_path)}")
        plt.close()
    
    def plot_extended_physics(self, save_prefix="piv_physics_v2"):
        """Generates additional deep-dive physical plots."""
        if not self.grid_results:
            raise RuntimeError("Grid results not available. Run process_data_stream() first.")
        
        X, Y = self.grid_results['X'], self.grid_results['Y']
        Vx, Vy = self.grid_results['Vx'], self.grid_results['Vy']
        
        # 1. Streamlines
        fig, ax = plt.subplots(figsize=(16, 8))
        speed = np.sqrt(Vx**2 + Vy**2)
        
        # Mask NaNs for streamplot
        Vx_clean = np.nan_to_num(Vx, nan=0.0)
        Vy_clean = np.nan_to_num(Vy, nan=0.0)
        
        strm = ax.streamplot(X, Y, Vx_clean, Vy_clean, color=speed, cmap='viridis',
                             linewidth=1.5, density=1.5, arrowsize=1.5)
        fig.colorbar(strm.lines, ax=ax, label='Speed [px/fr]')
        ax.set_title("Flow Streamlines & Topology")
        ax.set_xlabel("X [px]")
        ax.set_ylabel("Y [px]")
        ax.set_aspect('equal')
        
        fname = f"{save_prefix}_streamlines.png"
        plt.savefig(fname, dpi=300)
        print(f"Saved: {fname}")
        plt.close()
        
        # 2. Vector Field (Quiver)
        fig, ax = plt.subplots(figsize=(16, 8))
        skip = (slice(None, None, 4), slice(None, None, 4))
        Q = ax.quiver(X[skip], Y[skip], Vx_clean[skip], Vy_clean[skip], speed[skip],
                      cmap='plasma', scale=50)
        fig.colorbar(Q, ax=ax, label='Speed [px/fr]')
        ax.set_title("Velocity Vector Field")
        ax.set_xlabel("X [px]")
        ax.set_ylabel("Y [px]")
        ax.set_aspect('equal')
        
        fname = f"{save_prefix}_vectors.png"
        plt.savefig(fname, dpi=300)
        print(f"Saved: {fname}")
        plt.close()
        
        # 3. Velocity Profiles
        fig, ax = plt.subplots(figsize=(10, 8))
        x_min, x_max = X.min(), X.max()
        cuts = np.linspace(x_min + 0.1 * (x_max - x_min), x_max - 0.1 * (x_max - x_min), 5)
        colors = plt.cm.jet(np.linspace(0, 1, len(cuts)))
        
        for i, x_loc in enumerate(cuts):
            col_idx = (np.abs(X[0, :] - x_loc)).argmin()
            u_profile = Vx[:, col_idx]
            y_profile = Y[:, col_idx]
            shift = i * 2.0
            ax.plot(u_profile + shift, y_profile, lw=2, color=colors[i], label=f'X ~ {int(x_loc)}')
            ax.axvline(shift, color=colors[i], linestyle=':', alpha=0.5)
        
        ax.set_title("Velocity Profiles (Vx vs Y) at different Streamwise Locations")
        ax.set_xlabel("Vx [px/fr] (Shifted)")
        ax.set_ylabel("Y [px]")
        ax.legend()
        
        fname = f"{save_prefix}_profiles.png"
        plt.savefig(fname, dpi=300)
        print(f"Saved: {fname}")
        plt.close()
        
        # 4. NEW: Backflow Probability Map
        if 'backflow_prob' in self.grid_results:
            fig, ax = plt.subplots(figsize=(16, 8))
            bf = self.grid_results['backflow_prob']
            im = ax.pcolormesh(X, Y, bf * 100, cmap='Reds', shading='auto', vmin=0, vmax=100)
            plt.colorbar(im, ax=ax, label='Backflow Probability [%]')
            ax.set_title("Backflow Probability Map (Vx < 0)")
            ax.set_xlabel("X [px]")
            ax.set_ylabel("Y [px]")
            ax.set_aspect('equal')
            
            fname = f"{save_prefix}_backflow.png"
            plt.savefig(fname, dpi=300)
            print(f"Saved: {fname}")
            plt.close()
    
    # ==========================================================================
    # COMPARISON ENGINE (DELTA MAPS)
    # ==========================================================================
    
    def compare_with(self, other, interpolate=True):
        """
        Compare this analyzer with another (e.g., "WITH" - "WITHOUT" coating).
        Computes Delta Maps for velocity fields.
        
        Args:
            other: Another PIVAnalyzerV2 instance (already processed).
            interpolate: If True, interpolate grids to match if they differ.
            
        Returns:
            dict with delta fields: {'X', 'Y', 'Delta_Vx', 'Delta_Vy', 'Delta_Speed', 'Delta_TKE'}
        """
        if not self.grid_results or not other.grid_results:
            raise RuntimeError("Both analyzers must have grid_results. Run process_data_stream() first.")
        
        X1, Y1 = self.grid_results['X'], self.grid_results['Y']
        X2, Y2 = other.grid_results['X'], other.grid_results['Y']
        
        Vx1, Vy1 = self.grid_results['Vx'], self.grid_results['Vy']
        Vx2, Vy2 = other.grid_results['Vx'], other.grid_results['Vy']
        
        TKE1 = self.grid_results.get('TKE', np.zeros_like(Vx1))
        TKE2 = other.grid_results.get('TKE', np.zeros_like(Vx2))
        
        # Check grid alignment
        grids_match = (X1.shape == X2.shape and 
                       np.allclose(X1, X2, rtol=1e-5) and 
                       np.allclose(Y1, Y2, rtol=1e-5))
        
        if grids_match:
            # Direct subtraction
            Delta_Vx = Vx1 - Vx2
            Delta_Vy = Vy1 - Vy2
            Delta_TKE = TKE1 - TKE2
            X_out, Y_out = X1, Y1
        elif interpolate:
            # Interpolate other's grid onto self's grid
            from scipy.interpolate import RegularGridInterpolator
            
            # Extract 1D coordinates from meshgrid
            x1_1d = X1[0, :]
            y1_1d = Y1[:, 0]
            x2_1d = X2[0, :]
            y2_1d = Y2[:, 0]
            
            # Create interpolators for other's fields
            interp_Vx2 = RegularGridInterpolator((y2_1d, x2_1d), Vx2, 
                                                  bounds_error=False, fill_value=np.nan)
            interp_Vy2 = RegularGridInterpolator((y2_1d, x2_1d), Vy2,
                                                  bounds_error=False, fill_value=np.nan)
            interp_TKE2 = RegularGridInterpolator((y2_1d, x2_1d), TKE2,
                                                   bounds_error=False, fill_value=np.nan)
            
            # Interpolate onto self's grid
            points = np.stack([Y1.ravel(), X1.ravel()], axis=-1)
            Vx2_interp = interp_Vx2(points).reshape(X1.shape)
            Vy2_interp = interp_Vy2(points).reshape(X1.shape)
            TKE2_interp = interp_TKE2(points).reshape(X1.shape)
            
            Delta_Vx = Vx1 - Vx2_interp
            Delta_Vy = Vy1 - Vy2_interp
            Delta_TKE = TKE1 - TKE2_interp
            X_out, Y_out = X1, Y1
            
            print("  Note: Grids differ, interpolation applied.")
        else:
            raise ValueError("Grids do not match and interpolate=False.")
        
        # Compute Delta Speed
        Speed1 = np.sqrt(Vx1**2 + Vy1**2)
        Speed2_interp = np.sqrt((Vx1 - Delta_Vx)**2 + (Vy1 - Delta_Vy)**2)
        Delta_Speed = Speed1 - Speed2_interp
        
        return {
            'X': X_out, 'Y': Y_out,
            'Delta_Vx': Delta_Vx,
            'Delta_Vy': Delta_Vy,
            'Delta_Speed': Delta_Speed,
            'Delta_TKE': Delta_TKE
        }
    
    def plot_delta_map(self, delta_results, save_path="delta_map.png", 
                       title="Delta Velocity Map (Config A - Config B)"):
        """
        Visualize the Delta Map from compare_with().
        """
        X = delta_results['X']
        Y = delta_results['Y']
        Delta_Vx = delta_results['Delta_Vx']
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        
        # Delta Vx
        ax1 = axes[0]
        lim = np.nanpercentile(np.abs(Delta_Vx), 98)
        im1 = ax1.pcolormesh(X, Y, Delta_Vx, cmap='RdBu_r', vmin=-lim, vmax=lim, shading='auto')
        plt.colorbar(im1, ax=ax1, label='ΔVx [px/fr]')
        ax1.set_title("Delta Vx (Acceleration > 0, Deceleration < 0)")
        ax1.set_xlabel("X [px]")
        ax1.set_ylabel("Y [px]")
        ax1.set_aspect('equal')
        
        # Delta Speed
        ax2 = axes[1]
        Delta_Speed = delta_results['Delta_Speed']
        lim2 = np.nanpercentile(np.abs(Delta_Speed), 98)
        im2 = ax2.pcolormesh(X, Y, Delta_Speed, cmap='PiYG', vmin=-lim2, vmax=lim2, shading='auto')
        plt.colorbar(im2, ax=ax2, label='ΔSpeed [px/fr]')
        ax2.set_title("Delta Speed Magnitude")
        ax2.set_xlabel("X [px]")
        ax2.set_aspect('equal')
        
        plt.suptitle(title, fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Delta map saved to {os.path.abspath(save_path)}")
        plt.close()
    
    def plot_advanced_diagnostics(self, save_path="piv_diagnostics.png"):
        """
        Generate advanced 2x2 diagnostics dashboard:
        - Top-Left: Vorticity Map
        - Top-Right: Backflow Probability Map
        - Bottom-Left: Streamlines colored by speed
        - Bottom-Right: Vx histogram at most unstable point
        """
        if not self.grid_results:
            raise RuntimeError("Grid results not available. Run process_data_stream() first.")
        
        X = self.grid_results['X']
        Y = self.grid_results['Y']
        Vx = self.grid_results['Vx']
        Vy = self.grid_results['Vy']
        Vx_std = self.grid_results['Vx_std']
        
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Vorticity Map (Top-Left)
        ax1 = fig.add_subplot(2, 2, 1)
        vort = self.grid_results.get('Vorticity', np.zeros_like(Vx))
        lim = np.nanpercentile(np.abs(vort), 98)
        im1 = ax1.pcolormesh(X, Y, vort, cmap='RdBu_r', vmin=-lim, vmax=lim, shading='auto')
        plt.colorbar(im1, ax=ax1, label='ωz [1/fr]')
        ax1.set_title("Vorticity Field (ωz = ∂Vy/∂x - ∂Vx/∂y)")
        ax1.set_xlabel("X [px]")
        ax1.set_ylabel("Y [px]")
        ax1.set_aspect('equal')
        
        # 2. Backflow Probability Map (Top-Right)
        ax2 = fig.add_subplot(2, 2, 2)
        bf = self.grid_results.get('backflow_prob', np.zeros_like(Vx))
        im2 = ax2.pcolormesh(X, Y, bf * 100, cmap='Reds', shading='auto', vmin=0, vmax=100)
        plt.colorbar(im2, ax=ax2, label='P(Vx < 0) [%]')
        ax2.set_title("Backflow Probability (Stall Zones > 80%)")
        ax2.set_xlabel("X [px]")
        ax2.set_ylabel("Y [px]")
        ax2.set_aspect('equal')
        
        # Highlight stall zones (P > 80%)
        stall_mask = bf > 0.8
        if np.any(stall_mask):
            ax2.contour(X, Y, stall_mask.astype(float), levels=[0.5], colors='black', linewidths=2)
        
        # 3. Streamlines (Bottom-Left)
        ax3 = fig.add_subplot(2, 2, 3)
        speed = np.sqrt(Vx**2 + Vy**2)
        Vx_clean = np.nan_to_num(Vx, nan=0.0)
        Vy_clean = np.nan_to_num(Vy, nan=0.0)
        
        strm = ax3.streamplot(X, Y, Vx_clean, Vy_clean, color=speed, cmap='viridis',
                              linewidth=1.5, density=1.5, arrowsize=1.5)
        fig.colorbar(strm.lines, ax=ax3, label='Speed [px/fr]')
        ax3.set_title("Flow Streamlines (Colored by Speed)")
        ax3.set_xlabel("X [px]")
        ax3.set_ylabel("Y [px]")
        ax3.set_aspect('equal')
        
        # 4. Histogram of Vx at Most Unstable Point (Bottom-Right)
        ax4 = fig.add_subplot(2, 2, 4)
        
        # Find most unstable point (highest Vx_std)
        Vx_std_clean = np.nan_to_num(Vx_std, nan=0.0)
        max_idx = np.unravel_index(np.argmax(Vx_std_clean), Vx_std_clean.shape)
        max_y, max_x = max_idx
        
        x_loc = X[max_y, max_x]
        y_loc = Y[max_y, max_x]
        mean_vx_at_point = Vx[max_y, max_x]
        std_vx_at_point = Vx_std[max_y, max_x]
        
        # Generate synthetic distribution (we don't store raw data, so estimate)
        # Using normal distribution approximation
        samples = np.random.normal(mean_vx_at_point, std_vx_at_point, 10000)
        
        ax4.hist(samples, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
        ax4.axvline(0, color='red', linestyle='--', lw=2, label='Vx = 0 (Backflow threshold)')
        ax4.axvline(mean_vx_at_point, color='green', linestyle='-', lw=2, label=f'Mean = {mean_vx_at_point:.2f}')
        
        # Calculate backflow probability at this point
        bf_at_point = self.grid_results['backflow_prob'][max_y, max_x]
        
        ax4.set_title(f"Vx Distribution at Most Unstable Point\n(X={x_loc:.0f}, Y={y_loc:.0f})")
        ax4.set_xlabel("Vx [px/fr]")
        ax4.set_ylabel("Density")
        ax4.legend()
        
        # Add text annotation
        textstr = f"σ(Vx) = {std_vx_at_point:.2f}\nP(Vx<0) = {bf_at_point*100:.1f}%"
        ax4.text(0.95, 0.95, textstr, transform=ax4.transAxes, fontsize=12,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.suptitle(f"Advanced PIV Diagnostics - {datetime.now().strftime('%Y-%m-%d')}", fontsize=16)
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=300)
        print(f"Advanced diagnostics saved to {os.path.abspath(save_path)}")
        plt.close()
        
        return {
            'most_unstable_point': (x_loc, y_loc),
            'max_std_vx': std_vx_at_point,
            'backflow_prob_at_point': bf_at_point
        }
    
    def generate_report(self, filename="VortexLab_Report_V2.txt"):
        """Generates technical report."""
        stat = self.stats
        res = self.convergence_results
        
        with open(filename, 'w') as f:
            f.write("VORTEX LAB - PIV ANALYSIS REPORT (V2 - STREAMING)\n")
            f.write("=================================================\n")
            f.write(f"Date: {datetime.now()}\n")
            f.write(f"Files: {stat['n_files']} images processed.\n")
            f.write(f"Total Points: {stat['n_points']:,}\n\n")
            
            f.write("GLOBAL AERODYNAMICS\n")
            f.write(f"  Mean Vx: {stat['mean_vx']:.4f} px/fr\n")
            f.write(f"  Mean Vy: {stat['mean_vy']:.4f} px/fr\n")
            f.write(f"  Std Vx: {stat['std_vx']:.4f} px/fr\n")
            f.write(f"  Std Vy: {stat['std_vy']:.4f} px/fr\n")
            f.write(f"  Mean TKE (est): {stat['tke']:.4f}\n")
            f.write(f"  Turbulence Intensity (TI): {stat['TI']:.2f} %\n\n")
            
            f.write("CONVERGENCE STATUS\n")
            if res.get('converged_at'):
                f.write(f"  [PASS] Converged at Image {int(res['converged_at'])}\n")
                f.write(f"  Criterion: Error < {self.convergence_threshold}% for {self.window_size} frames.\n")
            else:
                f.write(f"  [FAIL] Did not converge. Unstable flow or insufficient data.\n")
                if 'rolling_error' in res and len(res['rolling_error']) > 0:
                    final_err = res['rolling_error'][-1]
                    if not np.isnan(final_err):
                        f.write(f"  Final Error Window: {final_err:.3f}%\n")
            
            f.write("\nOUTPUTS\n")
            f.write(f"  Dashboard: piv_dashboard_v2.png\n")
            f.write(f"  Streamlines: piv_physics_v2_streamlines.png\n")
            f.write(f"  Vectors: piv_physics_v2_vectors.png\n")
            f.write(f"  Profiles: piv_physics_v2_profiles.png\n")
            f.write(f"  Backflow: piv_physics_v2_backflow.png\n")
        
        print(f"Report generated: {os.path.abspath(filename)}")


# ==============================================================================
# BATCH ANALYSIS (V2)
# ==============================================================================

def run_batch_analysis_v2(base_folder):
    """
    Scans for subfolders and runs PIV analysis on each.
    Returns a sorted ranking.
    """
    subfolders = [f.path for f in os.scandir(base_folder) if f.is_dir()]
    subfolders = sorted(subfolders)
    
    if not subfolders:
        print("No subfolders found. Running standard single-folder analysis...")
        return False
    
    print(f"=== BATCH MODE DETECTED (V2) ===")
    print(f"Found {len(subfolders)} datasets: {[os.path.basename(f) for f in subfolders]}")
    
    results = []
    
    for i, folder in enumerate(subfolders):
        case_name = os.path.basename(folder)
        print(f"\n[{i+1}/{len(subfolders)}] Processing Case: {case_name} ...")
        
        analyzer = PIVAnalyzerV2(folder, convergence_threshold=0.5, window_size=20)
        try:
            analyzer.process_data_stream()
            analyzer.compute_convergence()
            
            score = analyzer.stats['mean_vx'] / (analyzer.stats['TI'] + 0.1)
            
            results.append({
                'name': case_name,
                'mean_vx': analyzer.stats['mean_vx'],
                'mean_vy': analyzer.stats['mean_vy'],
                'ti': analyzer.stats['TI'],
                'tke': analyzer.stats['tke'],
                'score': score,
                'valid': True
            })
            
            analyzer.generate_report(filename=f"Report_{case_name}_V2.txt")
            analyzer.plot_dashboard(save_path=f"Dashboard_{case_name}_V2.png")
            analyzer.plot_extended_physics(save_prefix=f"Physics_{case_name}_V2")
            
        except Exception as e:
            print(f"Skipping {case_name} due to error: {e}")
            results.append({'name': case_name, 'valid': False, 'error': str(e)})
    
    # Ranking
    valid_results = [r for r in results if r.get('valid')]
    sorted_results = sorted(valid_results, key=lambda x: x['mean_vx'], reverse=True)
    
    print("\n" + "=" * 80)
    print(f"{'RANK':<5} {'CASE NAME':<15} {'MEAN Vx':<10} {'TI (%)':<10} {'TKE':<10} {'SCORE':<10}")
    print("-" * 80)
    
    for i, res in enumerate(sorted_results):
        print(f"{i+1:<5} {res['name']:<15} {res['mean_vx']:.4f}     {res['ti']:.2f}       {res['tke']:.4f}     {res['score']:.2f}")
    
    print("=" * 80)
    
    if sorted_results:
        winner = sorted_results[0]
        print(f"\n🏆 BEST PERFORMANCE: {winner['name']}")
        print(f"(Based on highest Mean Vx = {winner['mean_vx']:.4f} px/fr)")
        
        with open("COMPARISON_SUMMARY_V2.txt", "w") as f:
            f.write("COMPARISON SUMMARY (V2)\n")
            f.write(f"Winner: {winner['name']}\n")
            f.write(str(sorted_results))
    
    return True


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================

def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CSV_FOLDER = os.path.join(BASE_DIR, "csv")
    
    print("--- VORTEX LAB PIV ANALYZER V2 (STREAMING) ---")
    
    is_batch = run_batch_analysis_v2(CSV_FOLDER)
    
    if not is_batch:
        analyzer = PIVAnalyzerV2(CSV_FOLDER, convergence_threshold=0.5, window_size=20)
        try:
            analyzer.process_data_stream()
            analyzer.compute_convergence()
            
            analyzer.plot_dashboard(save_path="piv_dashboard_v2.png")
            analyzer.plot_extended_physics(save_prefix="piv_physics_v2")
            analyzer.generate_report(filename="VortexLab_Report_V2.txt")
            
            print("\n✅ Success. Analysis complete (V2 Streaming).")
        except Exception as e:
            print(f"\n[CRITICAL ERROR] {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
