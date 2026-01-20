"""
VortexLab V4.1 - Presentation-Ready Analysis
=============================================
Generates publication-quality visuals for expert presentations.

Usage:
    python analyze_v4_pro.py A-6  # Single folder
    python analyze_v4_pro.py      # All folders
"""

import os
import sys
import numpy as np
from datetime import datetime

from piv_analyzer_v2 import PIVAnalyzerV2
from utils.file_manager import get_output_manager
from physics.advanced_metrics import (
    compute_q_criterion_from_grid,
    find_vortex_centers,
    compute_anisotropy_metrics
)
from physics.performance_kpi import (
    analyze_wake_profiles,
    compute_mdr,
    generate_diagnostic_text
)
from physics.backflow import find_most_unstable_point
from visuals.plotting_pro import (
    plot_streamlines_pro,
    plot_profiles_pro,
    plot_backflow_pro,
    plot_q_criterion_pro,
    plot_tke_pro
)
from visuals.style import apply_vortexlab_style


def run_v4_pro_analysis(folder_name: str = None):
    """
    Run V4.1 Pro analysis with presentation-ready outputs.
    """
    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_dir = os.path.join(base_dir, "csv")
    
    # Initialize output manager
    output = get_output_manager()
    output.set_project_root(base_dir)
    output_folder = output.create_run_folder()
    
    print("╔═══════════════════════════════════════════════════════════════════╗")
    print("║  VortexLab V4.1 'Presentation-Ready' - Diagnostic Aérodynamique   ║")
    print("╠═══════════════════════════════════════════════════════════════════╣")
    print(f"║  Output: {output_folder[:60]}")
    print("╚═══════════════════════════════════════════════════════════════════╝\n")
    
    # Apply professional style globally
    apply_vortexlab_style()
    
    # Find folders
    if folder_name:
        subdirs = [folder_name]
    else:
        subdirs = sorted([d for d in os.listdir(csv_dir) 
                          if os.path.isdir(os.path.join(csv_dir, d))])
    
    valid_folders = []
    for subdir in subdirs:
        meta = PIVAnalyzerV2.parse_deployment_metadata(subdir)
        if meta:
            valid_folders.append((subdir, meta))
    
    if not valid_folders:
        print("Aucun dossier valide trouvé.")
        return
    
    print(f"Dossiers à analyser: {len(valid_folders)}\n")
    
    all_results = {}
    
    for i, (subdir, meta) in enumerate(valid_folders):
        print(f"\n{'═'*70}")
        print(f"[{i+1}/{len(valid_folders)}] {subdir} (Coating: {meta['coating']}, Pos: {meta['axis_position']}mm)")
        print('═'*70)
        
        folder_path = os.path.join(csv_dir, subdir)
        analyzer = PIVAnalyzerV2(folder_path, file_pattern="*.csv")
        
        try:
            # Process
            analyzer.process_data_stream()
            analyzer.compute_convergence()
            
            # Output subfolder
            out_subdir = os.path.join(output_folder, subdir)
            os.makedirs(out_subdir, exist_ok=True)
            
            # ═══════════════════════════════════════════════════════════
            # V4 PHYSICS
            # ═══════════════════════════════════════════════════════════
            print("  Calcul des métriques avancées...")
            
            # Q-Criterion
            Q = compute_q_criterion_from_grid(analyzer.grid_results)
            analyzer.grid_results['Q'] = Q
            
            vortex_centers = find_vortex_centers(
                Q, analyzer.grid_results['X'], analyzer.grid_results['Y'],
                threshold_percentile=85
            )
            
            # Anisotropy
            aniso = compute_anisotropy_metrics(analyzer.grid_results)
            
            # Wake analysis
            wake = analyze_wake_profiles(analyzer.grid_results, n_profiles=5)
            theta_mean = wake['theta_mean']
            h_mean = wake['shape_factor_mean']
            u_freestream = wake['profiles'][0]['u_freestream'] if wake['profiles'] else None
            
            print(f"    Vortex: {len(vortex_centers)} | H={h_mean:.2f} | θ={theta_mean:.1f}px")
            
            # ═══════════════════════════════════════════════════════════
            # V4.1 PRO VISUALS
            # ═══════════════════════════════════════════════════════════
            print("  Génération des visuels Pro...")
            
            # 1. Streamlines Pro
            plot_streamlines_pro(
                analyzer.grid_results,
                save_path=os.path.join(out_subdir, f"{subdir}_streamlines_pro.png"),
                config_name=subdir
            )
            
            # 2. Profiles Pro with shadow fill
            plot_profiles_pro(
                analyzer.grid_results,
                save_path=os.path.join(out_subdir, f"{subdir}_profiles_pro.png"),
                config_name=subdir,
                shape_factor=h_mean,
                u_freestream=u_freestream
            )
            
            # 3. Backflow Pro with discrete contours
            plot_backflow_pro(
                analyzer.grid_results,
                save_path=os.path.join(out_subdir, f"{subdir}_backflow_pro.png"),
                config_name=subdir
            )
            
            # 4. Q-Criterion Pro (vortex only)
            plot_q_criterion_pro(
                analyzer.grid_results,
                Q,
                vortex_centers,
                save_path=os.path.join(out_subdir, f"{subdir}_vortex_pro.png"),
                config_name=subdir,
                show_only_vortex=True
            )
            
            # 5. TKE Pro
            plot_tke_pro(
                analyzer.grid_results,
                save_path=os.path.join(out_subdir, f"{subdir}_tke_pro.png"),
                config_name=subdir
            )
            
            # ═══════════════════════════════════════════════════════════
            # REPORT
            # ═══════════════════════════════════════════════════════════
            bf_fraction = np.nanmean(analyzer.grid_results['backflow_prob'] > 0.5)
            
            diagnostic_text = generate_diagnostic_text(
                theta=theta_mean,
                shape_factor=h_mean,
                backflow_fraction=bf_fraction,
                q_vortex_count=len(vortex_centers),
                anisotropy=aniso['mean_anisotropy']
            )
            
            report_path = os.path.join(out_subdir, f"Report_{subdir}.txt")
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"{'═'*65}\n")
                f.write(f"  RAPPORT V4.1 PRO - VortexLab Insight\n")
                f.write(f"  Configuration: {subdir} | Position: {meta['axis_position']}mm\n")
                f.write(f"  Date: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n")
                f.write(f"{'═'*65}\n\n")
                f.write(f"MÉTRIQUES\n")
                f.write(f"─────────\n")
                f.write(f"• Vx moyen: {analyzer.stats['mean_vx']:.2f} px/fr\n")
                f.write(f"• TI: {analyzer.stats['TI']:.1f}%\n")
                f.write(f"• θ (momentum): {theta_mean:.1f} px\n")
                f.write(f"• H (shape factor): {h_mean:.2f}\n")
                f.write(f"• Vortex: {len(vortex_centers)}\n")
                f.write(f"• Backflow >50%: {bf_fraction*100:.1f}%\n\n")
                f.write(f"DIAGNOSTIC\n")
                f.write(f"──────────\n")
                f.write(diagnostic_text)
                f.write(f"\n\n{'═'*65}\n")
            
            print(f"  ✓ Rapport: {report_path}")
            
            all_results[subdir] = {
                'coating': meta['coating'],
                'position': meta['axis_position'],
                'theta': theta_mean,
                'shape_factor': h_mean
            }
            
        except Exception as e:
            print(f"  ✗ Erreur: {e}")
            import traceback
            traceback.print_exc()
    
    # ═══════════════════════════════════════════════════════════════════
    # MDR COMPARISON
    # ═══════════════════════════════════════════════════════════════════
    print(f"\n{'═'*70}")
    print("ANALYSE COMPARATIVE MDR")
    print('═'*70)
    
    positions = set(r['position'] for r in all_results.values())
    
    for pos in sorted(positions):
        a_key = f"A{'+' if pos >= 0 else ''}{pos}"
        s_key = f"S{'+' if pos >= 0 else ''}{pos}"
        
        if a_key in all_results and s_key in all_results:
            mdr_result = compute_mdr(
                all_results[a_key]['theta'],
                all_results[s_key]['theta']
            )
            print(f"\nPosition {pos}mm: MDR = {mdr_result['mdr_percent']:.1f}%")
            print(f"  → {mdr_result['interpretation']}")
    
    print(f"\n{'═'*70}")
    print(f"✓ ANALYSE V4.1 PRO TERMINÉE")
    print(f"  Dossier: {output_folder}")
    print(f"{'═'*70}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_v4_pro_analysis(sys.argv[1])
    else:
        run_v4_pro_analysis()
