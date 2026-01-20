"""
VortexLab V4 "Insight Pro" - Full Analysis Pipeline
=====================================================
Generates annotated diagnostic outputs with Q-criterion, momentum deficit,
and French interpretation text.

Usage:
    python analyze_v4.py  # Analyzes all folders
    python analyze_v4.py A-6  # Analyzes specific folder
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
    compute_shear_layer_boundary,
    compute_anisotropy_metrics
)
from physics.performance_kpi import (
    analyze_wake_profiles,
    compute_mdr,
    generate_diagnostic_text
)
from physics.backflow import find_most_unstable_point
from visuals.annotations import (
    create_annotated_q_map,
    create_annotated_backflow_map
)


def run_v4_analysis(folder_name: str = None):
    """
    Run V4 Insight Pro analysis on specified folder(s).
    
    Args:
        folder_name: Specific folder to analyze, or None for all.
    """
    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_dir = os.path.join(base_dir, "csv")
    
    # Initialize output manager
    output = get_output_manager()
    output.set_project_root(base_dir)
    output_folder = output.create_run_folder()
    print(f"╔══════════════════════════════════════════════════════════════╗")
    print(f"║  VortexLab V4 'Insight Pro' - Diagnostic Aérodynamique      ║")
    print(f"╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Output: {output_folder}")
    print(f"╚══════════════════════════════════════════════════════════════╝\n")
    
    # Find folders to process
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
    
    # Store results for comparison
    all_results = {}
    
    # Process each folder
    for i, (subdir, meta) in enumerate(valid_folders):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(valid_folders)}] {subdir} (Revêtement: {meta['coating']}, Position: {meta['axis_position']})")
        print('='*60)
        
        folder_path = os.path.join(csv_dir, subdir)
        analyzer = PIVAnalyzerV2(folder_path, file_pattern="*.csv")
        
        try:
            # Process data
            analyzer.process_data_stream()
            analyzer.compute_convergence()
            
            # Create output subfolder
            out_subdir = os.path.join(output_folder, subdir)
            os.makedirs(out_subdir, exist_ok=True)
            
            # ═══════════════════════════════════════════════════════════
            # V4 PHYSICS: Q-CRITERION & VORTEX DETECTION
            # ═══════════════════════════════════════════════════════════
            print("  → Calcul du Q-Criterion...")
            Q = compute_q_criterion_from_grid(analyzer.grid_results)
            analyzer.grid_results['Q'] = Q
            
            # Find vortex centers
            vortex_centers = find_vortex_centers(
                Q, 
                analyzer.grid_results['X'],
                analyzer.grid_results['Y'],
                threshold_percentile=85
            )
            print(f"    Vortex détectés: {len(vortex_centers)}")
            
            # Shear layer boundary
            shear_x, shear_y = compute_shear_layer_boundary(
                Q,
                analyzer.grid_results['X'],
                analyzer.grid_results['Y']
            )
            
            # Anisotropy analysis
            aniso = compute_anisotropy_metrics(analyzer.grid_results)
            print(f"    Anisotropie moyenne: {aniso['mean_anisotropy']:.3f} "
                  f"({'Isotrope OK' if aniso['isotropic_valid'] else 'Non-isotrope'})")
            
            # ═══════════════════════════════════════════════════════════
            # V4 PERFORMANCE: MOMENTUM DEFICIT
            # ═══════════════════════════════════════════════════════════
            print("  → Analyse du déficit d'impulsion...")
            wake_analysis = analyze_wake_profiles(analyzer.grid_results, n_profiles=5)
            theta_mean = wake_analysis['theta_mean']
            h_mean = wake_analysis['shape_factor_mean']
            print(f"    θ moyen: {theta_mean:.2f} px")
            print(f"    Shape Factor H: {h_mean:.2f}")
            
            # ═══════════════════════════════════════════════════════════
            # V4 VISUALS: ANNOTATED MAPS
            # ═══════════════════════════════════════════════════════════
            print("  → Génération des cartes annotées...")
            
            # Q-criterion map
            q_map_path = os.path.join(out_subdir, f"{subdir}_Q_criterion.png")
            create_annotated_q_map(
                analyzer.grid_results['X'],
                analyzer.grid_results['Y'],
                Q,
                vortex_centers,
                shear_x, shear_y,
                save_path=q_map_path,
                title=f"Q-Criterion - {subdir} (Coating: {meta['coating']})"
            )
            
            # Backflow map with annotations
            most_unstable = find_most_unstable_point(
                analyzer.grid_results['backflow_prob'],
                analyzer.grid_results['X'],
                analyzer.grid_results['Y']
            )
            
            # Backflow fraction
            bf_prob = analyzer.grid_results['backflow_prob']
            backflow_fraction = np.nanmean(bf_prob > 0.5)
            
            metrics = {
                'theta': theta_mean,
                'shape_factor': h_mean,
                'backflow_fraction': backflow_fraction
            }
            
            bf_map_path = os.path.join(out_subdir, f"{subdir}_backflow_annotated.png")
            create_annotated_backflow_map(
                analyzer.grid_results['X'],
                analyzer.grid_results['Y'],
                bf_prob,
                most_unstable,
                metrics,
                save_path=bf_map_path,
                title=f"Backflow Probability - {subdir}"
            )
            
            # Standard dashboard
            dashboard_path = os.path.join(out_subdir, f"{subdir}_dashboard.png")
            analyzer.plot_dashboard(save_path=dashboard_path)
            
            # Extended physics
            physics_prefix = os.path.join(out_subdir, subdir)
            analyzer.plot_extended_physics(save_prefix=physics_prefix)
            
            # ═══════════════════════════════════════════════════════════
            # V4 DIAGNOSTIC: FRENCH REPORT
            # ═══════════════════════════════════════════════════════════
            diagnostic_text = generate_diagnostic_text(
                theta=theta_mean,
                shape_factor=h_mean,
                backflow_fraction=backflow_fraction,
                q_vortex_count=len(vortex_centers),
                anisotropy=aniso['mean_anisotropy']
            )
            
            report_path = os.path.join(out_subdir, f"Report_{subdir}.txt")
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"═══════════════════════════════════════════════════════════════\n")
                f.write(f"  RAPPORT V4 - VortexLab Insight Pro\n")
                f.write(f"  Configuration: {subdir}\n")
                f.write(f"  Date: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n")
                f.write(f"═══════════════════════════════════════════════════════════════\n\n")
                f.write(f"MÉTRIQUES CLÉS\n")
                f.write(f"--------------\n")
                f.write(f"• Vitesse moyenne: {analyzer.stats['mean_vx']:.2f} px/fr\n")
                f.write(f"• Intensité turbulence: {analyzer.stats['TI']:.1f}%\n")
                f.write(f"• TKE: {analyzer.stats['tke']:.2f} px²/fr²\n")
                f.write(f"• Épaisseur de QDM (θ): {theta_mean:.2f} px\n")
                f.write(f"• Shape Factor (H): {h_mean:.2f}\n")
                f.write(f"• Vortex détectés: {len(vortex_centers)}\n")
                f.write(f"• Anisotropie: {aniso['mean_anisotropy']*100:.1f}%\n")
                f.write(f"• Backflow (>50%): {backflow_fraction*100:.1f}% du domaine\n\n")
                f.write(f"DIAGNOSTIC AUTOMATIQUE\n")
                f.write(f"----------------------\n")
                f.write(diagnostic_text)
                f.write(f"\n\n═══════════════════════════════════════════════════════════════\n")
            
            print(f"  ✓ Rapport sauvegardé: {report_path}")
            
            # Store for comparison
            all_results[subdir] = {
                'coating': meta['coating'],
                'position': meta['axis_position'],
                'theta': theta_mean,
                'shape_factor': h_mean,
                'TI': analyzer.stats['TI'],
                'mean_vx': analyzer.stats['mean_vx'],
                'vortex_count': len(vortex_centers),
                'anisotropy': aniso['mean_anisotropy'],
                'backflow_fraction': backflow_fraction
            }
            
        except Exception as e:
            print(f"  ✗ Erreur: {e}")
            import traceback
            traceback.print_exc()
    
    # ═══════════════════════════════════════════════════════════════════
    # COMPARATIVE ANALYSIS (A vs S)
    # ═══════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("ANALYSE COMPARATIVE A vs S (MDR)")
    print('='*60)
    
    # Group by position
    positions = set(r['position'] for r in all_results.values())
    
    comparison_report = []
    for pos in sorted(positions):
        a_key = f"A{'+' if pos >= 0 else ''}{pos}"
        s_key = f"S{'+' if pos >= 0 else ''}{pos}"
        
        if a_key in all_results and s_key in all_results:
            theta_a = all_results[a_key]['theta']
            theta_s = all_results[s_key]['theta']
            
            mdr_result = compute_mdr(theta_a, theta_s)
            
            print(f"\nPosition {pos}:")
            print(f"  θ(A) = {theta_a:.2f} px, θ(S) = {theta_s:.2f} px")
            print(f"  MDR = {mdr_result['mdr_percent']:.1f}%")
            print(f"  → {mdr_result['interpretation']}")
            
            comparison_report.append({
                'position': pos,
                'theta_A': theta_a,
                'theta_S': theta_s,
                'mdr': mdr_result['mdr_percent'],
                'interpretation': mdr_result['interpretation']
            })
    
    # Save comparison report
    comp_report_path = os.path.join(output_folder, "Comparative_MDR_Report.txt")
    with open(comp_report_path, 'w', encoding='utf-8') as f:
        f.write("═══════════════════════════════════════════════════════════════\n")
        f.write("  RAPPORT COMPARATIF V4 - Momentum Deficit Ratio (MDR)\n")
        f.write(f"  Date: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n")
        f.write("═══════════════════════════════════════════════════════════════\n\n")
        
        for comp in comparison_report:
            f.write(f"POSITION {comp['position']} mm\n")
            f.write(f"  • θ (Alvéoles): {comp['theta_A']:.2f} px\n")
            f.write(f"  • θ (Sans):     {comp['theta_S']:.2f} px\n")
            f.write(f"  • MDR:          {comp['mdr']:.1f}%\n")
            f.write(f"  → {comp['interpretation']}\n\n")
        
        f.write("═══════════════════════════════════════════════════════════════\n")
        f.write("LÉGENDE MDR:\n")
        f.write("  MDR > 0% : Réduction de traînée (revêtement efficace)\n")
        f.write("  MDR < 0% : Augmentation de traînée (contre-productif)\n")
        f.write("═══════════════════════════════════════════════════════════════\n")
    
    print(f"\n✓ Rapport comparatif sauvegardé: {comp_report_path}")
    print(f"\n╔══════════════════════════════════════════════════════════════╗")
    print(f"║  ANALYSE V4 TERMINÉE                                        ║")
    print(f"║  Dossier de sortie: {output_folder}")
    print(f"╚══════════════════════════════════════════════════════════════╝")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_v4_analysis(sys.argv[1])
    else:
        run_v4_analysis()
