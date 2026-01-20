"""
PIV Analyzer V3 - Accumulators
==============================
Implements Welford's algorithm for numerically stable incremental statistics.

Classes:
    WelfordAccumulator: Single-pass mean/variance computation.
    GridAccumulator: 2D spatial statistics on a grid.

Reference:
    Welford, B. P. (1962). "Note on a method for calculating 
    corrected sums of squares and products".
"""

import numpy as np
from typing import Dict, Any, Optional


class WelfordAccumulator:
    """
    Implements Welford's online algorithm for numerically stable
    computation of mean and variance in a single pass.
    
    Update formulas:
        mean_new = mean_old + (x - mean_old) / n
        M2_new = M2_old + (x - mean_old) * (x - mean_new)
        variance = M2 / n  (Population variance)
    
    For batch updates, uses Chan's parallel algorithm for merging.
    
    Example:
        acc = WelfordAccumulator()
        acc.update_batch(np.array([1, 2, 3, 4, 5]))
        print(acc.mean, acc.std)
    """
    
    def __init__(self):
        self.n: int = 0
        self.mean: float = 0.0
        self.M2: float = 0.0  # Sum of squared differences from the mean
        
    def update(self, x: np.ndarray) -> None:
        """
        Update with a single value or array of values (point-by-point).
        
        Args:
            x: Single value or array of values to add.
        """
        x = np.asarray(x).flatten()
        for val in x:
            self.n += 1
            delta = val - self.mean
            self.mean += delta / self.n
            delta2 = val - self.mean
            self.M2 += delta * delta2
            
    def update_batch(self, values: np.ndarray) -> None:
        """
        Optimized batch update using Chan's parallel Welford merge.
        
        For large arrays, computes local stats then merges with
        the existing accumulator. More efficient than point-by-point.
        
        Args:
            values: Array of values to add.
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
    def variance(self) -> float:
        """Population variance."""
        return self.M2 / self.n if self.n > 0 else 0.0
    
    @property
    def std(self) -> float:
        """Population standard deviation."""
        return np.sqrt(self.variance)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get all statistics as a dictionary.
        
        Returns:
            dict with 'n', 'mean', 'std', 'var' keys.
        """
        return {
            'n': self.n, 
            'mean': self.mean, 
            'std': self.std, 
            'var': self.variance
        }


class GridAccumulator:
    """
    Accumulates statistics on a 2D grid for spatial analysis.
    
    Uses sum-based accumulation for each grid bin, then computes
    final statistics via E[X^2] - E[X]^2 formula.
    
    Also tracks backflow probability (Vx < 0) per cell.
    
    Args:
        x_edges: 1D array of X bin edges (length = nx + 1).
        y_edges: 1D array of Y bin edges (length = ny + 1).
    
    Example:
        x_edges = np.linspace(0, 100, 51)  # 50 bins
        y_edges = np.linspace(0, 100, 51)
        grid = GridAccumulator(x_edges, y_edges)
        grid.update(x_data, y_data, vx_data, vy_data)
        results = grid.finalize()
    """
    
    def __init__(self, x_edges: np.ndarray, y_edges: np.ndarray):
        self.x_edges = x_edges
        self.y_edges = y_edges
        self.nx = len(x_edges) - 1
        self.ny = len(y_edges) - 1
        
        # Per-bin accumulators (sum-based)
        self.count = np.zeros((self.ny, self.nx), dtype=np.int64)
        self.sum_vx = np.zeros((self.ny, self.nx))
        self.sum_vy = np.zeros((self.ny, self.nx))
        self.sum_vx2 = np.zeros((self.ny, self.nx))
        self.sum_vy2 = np.zeros((self.ny, self.nx))
        
        # Backflow accumulator (Vx < 0)
        self.backflow_count = np.zeros((self.ny, self.nx), dtype=np.int64)
        
    def update(self, x: np.ndarray, y: np.ndarray, 
               vx: np.ndarray, vy: np.ndarray) -> None:
        """
        Update grid accumulators with new data points.
        
        Uses histogram binning for efficient spatial accumulation.
        Points outside the grid bounds are ignored.
        
        Args:
            x: Array of X coordinates.
            y: Array of Y coordinates.
            vx: Array of Vx velocity components.
            vy: Array of Vy velocity components.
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
        
        # Backflow: Vx < 0
        backflow_mask = vx_valid < 0
        np.add.at(self.backflow_count, (iy[backflow_mask], ix[backflow_mask]), 1)
        
    def finalize(self) -> Dict[str, np.ndarray]:
        """
        Compute final statistics from accumulated sums.
        
        Returns:
            dict with keys:
                - 'X', 'Y': 2D meshgrid of cell centers
                - 'Vx', 'Vy': Mean velocity components
                - 'Vx_std', 'Vy_std': Standard deviation
                - 'count': Number of points per cell
                - 'backflow_prob': Probability of Vx < 0 per cell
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
            
            # Backflow probability per cell
            backflow_prob = self.backflow_count / count_safe
        
        # Grid centers (for plotting)
        xc = 0.5 * (self.x_edges[:-1] + self.x_edges[1:])
        yc = 0.5 * (self.y_edges[:-1] + self.y_edges[1:])
        X, Y = np.meshgrid(xc, yc)
        
        return {
            'X': X, 'Y': Y,
            'Vx': mean_vx, 'Vy': mean_vy,
            'Vx_std': std_vx, 'Vy_std': std_vy,
            'count': self.count,
            'backflow_prob': backflow_prob
        }
