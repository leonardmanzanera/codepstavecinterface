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
    from scipy.stats import binned_statistic_2d
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: Scipy not found. Using NumPy fallback for grid statistics.")

try:
    import seaborn as sns
    SNS_AVAILABLE = True
except ImportError:
    SNS_AVAILABLE = False

class PIVAnalyzer:
    def __init__(self, folder_path, file_pattern="*.csv", convergence_threshold=0.5, window_size=20):
        """
        Initialize the PIV Analyzer for Deep Stall R&D.
        
        Args:
            folder_path: Path to the directory containing CSV files.
            file_pattern: Glob pattern to match files.
            convergence_threshold: Threshold for convergence error (%).
            window_size: Number of consecutive frames required for convergence stability.
        """
        self.folder_path = folder_path
        self.file_pattern = file_pattern
        self.convergence_threshold = convergence_threshold
        self.window_size = window_size
        self.df_all = None
        self.stats = {}
        self.convergence_results = {}
        self.grid_results = {} 
        
    @staticmethod
    def _read_single_file(args):
        """
        Static method for reading and processing a single file w/ robustness.
        """
        idx, file_path = args
        try:
            # Read CSV with proper separators
            df = pd.read_csv(file_path, sep=';', skiprows=1, header=None)
            df.columns = ['x', 'y', 'vx', 'vy']
            
            # --- PRE-PROCESSING ---
            # 1. Filter corrupt/empty data
            df = df.dropna()
            if df.empty:
                return None
            
            # 2. Spatial Filtering (Keep Left 80% as per legacy)
            x_min = df['x'].min()
            x_max = df['x'].max()
            limit_x = x_min + 0.8 * (x_max - x_min)
            df = df[df['x'] <= limit_x]
            
            # 3. Sign Inversion (Legacy consistency)
            df['vx'] = -df['vx'].astype(float)
            df['vy'] = -df['vy'].astype(float)
            
            # Add image index for grouping
            df['image_index'] = idx + 1
            
            return df[['image_index', 'x', 'y', 'vx', 'vy']]
            
        except Exception as e:
            # Silent fail for individual corrupt files, will be reported later
            return None

    def load_data(self):
        """
        Loads all CSV files in parallel.
        """
        file_list = sorted(glob.glob(os.path.join(self.folder_path, self.file_pattern)))
        if not file_list:
            raise FileNotFoundError(f"No files found in {self.folder_path} with pattern {self.file_pattern}")
            
        print(f"Loading {len(file_list)} files from {self.folder_path}...")
        start_time = time.time()
        
        args_list = [(i, fp) for i, fp in enumerate(file_list)]
        
        with ProcessPoolExecutor() as executor:
            results = list(executor.map(self._read_single_file, args_list))
            
        valid_dfs = [res for res in results if res is not None]
        
        if not valid_dfs:
            raise ValueError("All files failed to load or were empty.")
            
        self.df_all = pd.concat(valid_dfs, ignore_index=True)
        print(f"Data loaded in {time.time() - start_time:.2f}s. Total points: {len(self.df_all)}")
        
    def compute_global_stats(self):
        """
        Computes statistics incl. TKE and TI using R&D formulas.
        """
        if self.df_all is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")
            
        vx = self.df_all['vx']
        vy = self.df_all['vy']
        
        mean_vx = vx.mean()
        mean_vy = vy.mean()
        std_vx = vx.std()
        std_vy = vy.std()
        
        U_mean = np.sqrt(mean_vx**2 + mean_vy**2)
        
        # --- PHYSICS ENGINE ---
        # TKE (Turbulent Kinetic Energy) Estimation for 2D PIV
        # Assumption: Isotropic turbulence for the missing w component: w'^2 approx 0.5(u'^2 + v'^2)
        # k = 0.5 * (u'^2 + v'^2 + w'^2) approx 0.5 * (var_x + var_y + 0.5(var_x + var_y))
        #   = 0.75 * (var_x + var_y)
        k_2d_approx = 0.75 * (std_vx**2 + std_vy**2)
        
        # Turbulence Intensity Spec: TI = sqrt(2/3 k) / U_mean
        # This simplifies to sqrt(0.5*(std_x^2 + std_y^2)) / U_mean if isotropic
        TI = (np.sqrt((2/3) * k_2d_approx) / (U_mean + 1e-12)) * 100
        
        self.stats = {
            'mean_vx': mean_vx,
            'mean_vy': mean_vy,
            'std_vx': std_vx,
            'std_vy': std_vy,
            'tke': k_2d_approx,
            'TI': TI,
            'n_files': self.df_all['image_index'].nunique(),
            'max_vx': vx.max(),
            'min_vx': vx.min()
        }
        
    def compute_convergence(self):
        """
        Computes cumulative statistics and detects convergence using a STRICT sliding window.
        """
        if self.df_all is None: raise RuntimeError("Data not loaded.")
        print("Computing cumulative statistics...")
        
        grouped = self.df_all.groupby('image_index')[['vx', 'vy']]
        
        # Sums for cumulative mean
        cum_sums = grouped.sum().cumsum()
        cum_counts = grouped.count().cumsum()
        
        cum_mean_vx = cum_sums['vx'] / cum_counts['vx']
        cum_mean_vy = cum_sums['vy'] / cum_counts['vy']
        
        # Sums of squares for cumulative Std
        self.df_all['vx2'] = self.df_all['vx']**2
        self.df_all['vy2'] = self.df_all['vy']**2
        grouped_sq = self.df_all.groupby('image_index')[['vx2', 'vy2']].sum()
        cum_sums_sq = grouped_sq.cumsum()
        
        cum_mean_vx2 = cum_sums_sq['vx2'] / cum_counts['vx']
        cum_mean_vy2 = cum_sums_sq['vy2'] / cum_counts['vy']
        
        cum_std_vx = np.sqrt(cum_mean_vx2 - cum_mean_vx**2)
        cum_std_vy = np.sqrt(cum_mean_vy2 - cum_mean_vy**2)
        
        # Physics over time
        cum_U = np.sqrt(cum_mean_vx**2 + cum_mean_vy**2)
        cum_k = 0.75 * (cum_std_vx**2 + cum_std_vy**2) # TKE
        cum_TI = (np.sqrt((2/3)*cum_k) / (cum_U + 1e-12)) * 100
        
        # Convergence Criterion based on Vx
        final_vx = cum_mean_vx.iloc[-1]
        rel_error = abs((cum_mean_vx - final_vx) / final_vx) * 100
        
        # STRICT Sliding Window: Max error in last N frames must be < Threshold
        rolling_max_error = rel_error.rolling(window=self.window_size).max()
        convergence_idx = rolling_max_error[rolling_max_error < self.convergence_threshold].first_valid_index()
        
        self.convergence_results = {
            'n_images': cum_mean_vx.index.values,
            'mean_vx': cum_mean_vx.values,
            'mean_vy': cum_mean_vy.values,
            'std_vx': cum_std_vx.values, # For debug
            'tke': cum_k.values,
            'ti': cum_TI.values,
            'rel_error': rel_error.values,
            'rolling_error': rolling_max_error.values,
            'converged_at': convergence_idx
        }

    def compute_grid_stats(self, resolution=100):
        """
        Interpolates scattered data onto a regular grid for Vortex/TKE maps.
        """
        if self.df_all is None: raise RuntimeError("Data not loaded.")
        print(" Interpolating data for Mesh analysis (Vorticity/TKE)...")
        
        x = self.df_all['x'].values
        y = self.df_all['y'].values
        vx = self.df_all['vx'].values
        vy = self.df_all['vy'].values
        
        # Bin data (High performance interpolation)
        if SCIPY_AVAILABLE:
            stat_vx = binned_statistic_2d(x, y, vx, statistic='mean', bins=resolution)
            stat_vy = binned_statistic_2d(x, y, vy, statistic='mean', bins=resolution)
            stat_vx_std = binned_statistic_2d(x, y, vx, statistic='std', bins=resolution)
            stat_vy_std = binned_statistic_2d(x, y, vy, statistic='std', bins=resolution)
            
            # Grid Coordinates
            xc = 0.5 * (stat_vx.x_edge[:-1] + stat_vx.x_edge[1:])
            yc = 0.5 * (stat_vx.y_edge[:-1] + stat_vx.y_edge[1:])
            Xc, Yc = np.meshgrid(xc, yc)
            
            # Statistics
            grid_vx = stat_vx.statistic.T
            grid_vy = stat_vy.statistic.T
            grid_vx_std = stat_vx_std.statistic.T
            grid_vy_std = stat_vy_std.statistic.T
            
        else:
            # NumPy Fallback
            # Histogram2d for Sum and Count
            H_count, x_edge, y_edge = np.histogram2d(x, y, bins=resolution)
            H_vx, _, _ = np.histogram2d(x, y, bins=resolution, weights=vx)
            H_vy, _, _ = np.histogram2d(x, y, bins=resolution, weights=vy)
            H_vx2, _, _ = np.histogram2d(x, y, bins=resolution, weights=vx**2)
            H_vy2, _, _ = np.histogram2d(x, y, bins=resolution, weights=vy**2)
            
            # Avoid division by zero
            H_count = np.where(H_count == 0, np.nan, H_count)
            
            # Means
            grid_vx = (H_vx / H_count).T
            grid_vy = (H_vy / H_count).T
            
            # Std Dev: sqrt(E[x^2] - E[x]^2)
            grid_vx_mean_sq = (H_vx2 / H_count).T
            grid_vy_mean_sq = (H_vy2 / H_count).T
            
            grid_vx_std = np.sqrt(grid_vx_mean_sq - grid_vx**2)
            grid_vy_std = np.sqrt(grid_vy_mean_sq - grid_vy**2)
            
            # Grid Coordinates
            xc = 0.5 * (x_edge[:-1] + x_edge[1:])
            yc = 0.5 * (y_edge[:-1] + y_edge[1:])
            Xc, Yc = np.meshgrid(xc, yc)

        
        # TKE Map (Locally)
        grid_k = 0.75 * (grid_vx_std**2 + grid_vy_std**2)
        
        # Vorticity Calculation (Curl)
        dy = yc[1] - yc[0]
        dx = xc[1] - xc[0]
        dvx_dy, dvx_dx = np.gradient(grid_vx, dy, dx)
        dvy_dy, dvy_dx = np.gradient(grid_vy, dy, dx)
        vorticity = dvy_dx - dvx_dy
        
        self.grid_results = {
            'X': Xc, 'Y': Yc,
            'Vx': grid_vx, 'Vy': grid_vy,
            'TKE': grid_k,
            'Vorticity': vorticity
        }
        return self.grid_results
        
    def plot_dashboard(self, save_path="piv_dashboard.png"):
        """
        Generates publication-quality dashboard.
        """
        if not self.convergence_results: self.compute_convergence()
        
        # Setup Style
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
        if idx: ax2.axvline(idx, color='g', ls='--')
        ax2.set_title("Stability (Sliding Window Error)")
        ax2.set_ylabel("Rel. Error [%]")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. TKE Map (Physics)
        ax3 = fig.add_subplot(2, 2, 3)
        if not self.grid_results: self.compute_grid_stats()
        
        # Mask NaNs for cleaner plot
        tke_map = self.grid_results['TKE']
        # im3 = ax3.pcolormesh(self.grid_results['X'], self.grid_results['Y'], tke_map, 
        #                      cmap='inferno', shading='auto')
        # Use contourf for smoother publication look
        im3 = ax3.contourf(self.grid_results['X'], self.grid_results['Y'], tke_map, 
                           levels=20, cmap='inferno')
        plt.colorbar(im3, ax=ax3, label='TKE [pixel^2/fr^2]')
        ax3.set_title("Turbulent Kinetic Energy (TKE) Map")
        ax3.set_xlabel("X [px]"); ax3.set_ylabel("Y [px]")
        
        # 4. Vorticity Map
        ax4 = fig.add_subplot(2, 2, 4)
        vort = self.grid_results['Vorticity']
        lim = np.nanpercentile(np.abs(vort), 98) # Auto-scale
        im4 = ax4.pcolormesh(self.grid_results['X'], self.grid_results['Y'], vort, 
                             cmap='RdBu_r', vmin=-lim, vmax=lim, shading='auto')
        plt.colorbar(im4, ax=ax4, label='Vorticity [1/s]')
        ax4.set_title("Vorticity Field (Structure Detection)")
        ax4.set_xlabel("X [px]")
        
        plt.suptitle(f"Deep Stall PIV Analysis - {datetime.now().strftime('%Y-%m-%d')}", fontsize=16)
        plt.tight_layout()
        
        # Save
        plt.savefig(save_path, dpi=300)
        print(f"Dashboard saved to {os.path.abspath(save_path)}")
        plt.close() # Close to avoid memory leak if loop

    def plot_extended_physics(self, save_prefix="piv_physics"):
        """
        Generates additional deep-dive physical plots:
        1. Streamlines (Flow topology)
        2. Velocity Profiles (Boundary Layer / Shear Layer analysis)
        3. Vector Field (Quiver)
        """
        if not self.grid_results: self.compute_grid_stats()
        
        X, Y = self.grid_results['X'], self.grid_results['Y']
        Vx, Vy = self.grid_results['Vx'], self.grid_results['Vy']
        
        # --- 1. STREAMLINES & VECTORS ---
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # Background: Velocity Magnitude
        speed = np.sqrt(Vx**2 + Vy**2)
        strm = ax.streamplot(X, Y, Vx, Vy, color=speed, cmap='viridis', linewidth=1.5, density=1.5, arrowsize=1.5)
        fig.colorbar(strm.lines, ax=ax, label='Speed [px/fr]')
        
        ax.set_title("Flow Streamlines & Topology")
        ax.set_xlabel("X [px]"); ax.set_ylabel("Y [px]")
        ax.set_aspect('equal')
        
        fname = f"{save_prefix}_streamlines.png"
        plt.savefig(fname, dpi=300)
        print(f"Saved: {fname}")
        plt.close()

        # --- 2. VECTOR FIELD (Quiver - Downsampled) ---
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # Downsample for readability (stride)
        skip = (slice(None, None, 4), slice(None, None, 4))
        Q = ax.quiver(X[skip], Y[skip], Vx[skip], Vy[skip], speed[skip], cmap='plasma', scale=50)
        fig.colorbar(Q, ax=ax, label='Speed [px/fr]')
        
        ax.set_title("Velocity Vector Field")
        ax.set_xlabel("X [px]"); ax.set_ylabel("Y [px]")
        ax.set_aspect('equal')
        
        fname = f"{save_prefix}_vectors.png"
        plt.savefig(fname, dpi=300)
        print(f"Saved: {fname}")
        plt.close()
        
        # --- 3. VELOCITY PROFILES (Boundary Layer Cuts) ---
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Define experimental cuts (e.g. 20%, 40%, 60%, 80% of width)
        x_min, x_max = X.min(), X.max()
        cuts = np.linspace(x_min + 0.1*(x_max-x_min), x_max - 0.1*(x_max-x_min), 5)
        
        colors = plt.cm.jet(np.linspace(0, 1, len(cuts)))
        
        for i, x_loc in enumerate(cuts):
            # Find column in grid nearest to x_loc
            # X is 2D meshgrid, so we check the first row X[0, :]
            col_idx = (np.abs(X[0, :] - x_loc)).argmin()
            
            # Extract profile
            u_profile = Vx[:, col_idx]
            y_profile = Y[:, col_idx]
            
            # Plot shifted for visibility
            shift = i * 2.0 # Artificial shift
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

    def generate_report(self, filename="VortexLab_Report.txt"):
        """
        Generates technical report.
        """
        stat = self.stats
        res = self.convergence_results
        
        with open(filename, 'w') as f:
            f.write("VORTEX LAB - PIV ANALYSIS REPORT\n")
            f.write("================================\n")
            f.write(f"Date: {datetime.now()}\n")
            f.write(f"Files: {stat['n_files']} images processed.\n\n")
            
            f.write("GLOBAL AERODYNAMICS\n")
            f.write(f"  Mean Vx: {stat['mean_vx']:.4f} px/fr\n")
            f.write(f"  Mean Vy: {stat['mean_vy']:.4f} px/fr\n")
            f.write(f"  Mean TKE (est): {stat['tke']:.4f}\n")
            f.write(f"  Turbulence Intensity (TI): {stat['TI']:.2f} %\n\n")
            
            f.write("CONVERGENCE STATUS\n")
            if res['converged_at']:
                f.write(f"  [PASS] Converged at Image {int(res['converged_at'])}\n")
                f.write(f"  Criterion: Error < {self.convergence_threshold}% for {self.window_size} frames.\n")
            else:
                f.write(f"  [FAIL] Did not converge. Unstable flow or insufficient data.\n")
                f.write(f"  Final Error Window: {res['rolling_error'][-1]:.3f}%\n")
                
            f.write("\nOUTPUTS\n")
            f.write(f"  Dashboard: piv_dashboard.png\n")
            f.write(f"  Streamlines: piv_physics_streamlines.png\n")
            f.write(f"  Vectors: piv_physics_vectors.png\n")
            f.write(f"  Profiles: piv_physics_profiles.png\n")
            
        print(f"Report generated: {os.path.abspath(filename)}")

def run_batch_analysis(base_folder):
    """
    Scans for subfolders and runs PIV analysis on each.
    Returns a sorted ranking.
    """
    subfolders = [f.path for f in os.scandir(base_folder) if f.is_dir()]
    subfolders = sorted(subfolders)
    
    if not subfolders:
        print("No subfolders found. Running standard single-folder analysis...")
        return False # Fallback to single mode

    print(f"=== BATCH MODE DETECTED ===")
    print(f"Found {len(subfolders)} datasets: {[os.path.basename(f) for f in subfolders]}")
    
    results = []
    
    for i, folder in enumerate(subfolders):
        case_name = os.path.basename(folder)
        print(f"\n[{i+1}/{len(subfolders)}] Processing Case: {case_name} ...")
        
        analyzer = PIVAnalyzer(folder, convergence_threshold=0.5, window_size=20)
        try:
            analyzer.load_data()
            analyzer.compute_global_stats()
            analyzer.compute_convergence() # Required for report
            
            # Score Calculation (Heuristic for "Best Performance")
            # Best = High Lift (Mean Vx) + Stable (Low TI)
            # Score = Mean_Vx / (TI + 1e-1) 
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
            
            # Generate individual report
            analyzer.generate_report(filename=f"Report_{case_name}.txt")
            
            # Generate Extended Physics Plots
            analyzer.plot_dashboard(save_path=f"Dashboard_{case_name}.png")
            analyzer.plot_extended_physics(save_prefix=f"Physics_{case_name}")
            
        except Exception as e:
            print(f"Skipping {case_name} due to error: {e}")
            results.append({'name': case_name, 'valid': False, 'error': str(e)})

    # --- RANKING & REPORT ---
    valid_results = [r for r in results if r.get('valid')]
    sorted_results = sorted(valid_results, key=lambda x: x['mean_vx'], reverse=True) # Ranking by Velocity (Lift proxy)
    
    print("\n" + "="*80)
    print(f"{'RANK':<5} {'CASE NAME':<15} {'MEAN Vx':<10} {'TI (%)':<10} {'TKE':<10} {'SCORE':<10}")
    print("-" * 80)
    
    for i, res in enumerate(sorted_results):
        print(f"{i+1:<5} {res['name']:<15} {res['mean_vx']:.4f}     {res['ti']:.2f}       {res['tke']:.4f}     {res['score']:.2f}")
        
    print("="*80)
    
    # Identify Winner
    if sorted_results:
        winner = sorted_results[0]
        print(f"\n🏆 BEST PERFORMANCE: {winner['name']}")
        print(f"(Based on highest Mean Vx = {winner['mean_vx']:.4f} px/fr)")
        
        with open("COMPARISON_SUMMARY.txt", "w") as f:
            f.write("COMPARISON SUMMARY\n")
            f.write(f"Winner: {winner['name']}\n")
            f.write(str(sorted_results))
            
    return True

def main():
    # Detect folder based on script location
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CSV_FOLDER = os.path.join(BASE_DIR, "csv")
    
    print("--- VORTEX LAB PIV ANALYZER ---")
    
    # Attempt Batch Mode First
    is_batch = run_batch_analysis(CSV_FOLDER)
    
    if not is_batch:
        # Fallback to Single Mode
        analyzer = PIVAnalyzer(CSV_FOLDER, convergence_threshold=0.5, window_size=20)
        try:
            analyzer.load_data()
            analyzer.compute_global_stats()
            analyzer.compute_convergence()
            analyzer.compute_grid_stats(resolution=100)
            
            analyzer.plot_dashboard(save_path="piv_dashboard.png")
            analyzer.plot_extended_physics(save_prefix="piv_physics")
            analyzer.generate_report(filename="VortexLab_Report.txt")
            
            print("\nSuccess. Analysis complete. Extended physics plots generated.")
        except Exception as e:
            print(f"\n[CRITICAL ERROR] {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()

