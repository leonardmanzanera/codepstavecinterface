"""
PIV Analyzer V4 - Performance KPIs
===================================
Momentum deficit, drag estimation, and wake recovery metrics.

Key formulas:
    - Displacement thickness: δ* = ∫(1 - U/U∞)dy
    - Momentum thickness: θ = ∫(U/U∞)(1 - U/U∞)dy
    - Shape factor: H = δ*/θ (H > 2.5 = separated flow)
    - Drag coefficient: Cd ≈ 2θ/c

Reference: Schlichting & Gersten, "Boundary Layer Theory"
"""

import numpy as np
from typing import Dict, Any, Optional, List


def compute_momentum_thickness(
    vx_profile: np.ndarray,
    y_coords: np.ndarray,
    u_freestream: Optional[float] = None
) -> Dict[str, float]:
    """
    Compute momentum and displacement thickness from velocity profile.
    
    These are key metrics for wake drag estimation.
    
    Args:
        vx_profile: 1D array of Vx vs Y
        y_coords: 1D array of Y coordinates
        u_freestream: Freestream velocity. If None, uses max(Vx) as estimate.
        
    Returns:
        dict with:
            - 'theta': Momentum thickness [same units as y]
            - 'delta_star': Displacement thickness
            - 'shape_factor': H = δ*/θ
            - 'u_freestream': Used freestream velocity
            - 'deficit_depth': Max velocity deficit
    """
    # Clean NaN values
    valid = ~np.isnan(vx_profile) & ~np.isnan(y_coords)
    vx = vx_profile[valid]
    y = y_coords[valid]
    
    if len(vx) < 3:
        return {
            'theta': np.nan,
            'delta_star': np.nan,
            'shape_factor': np.nan,
            'u_freestream': np.nan,
            'deficit_depth': np.nan
        }
    
    # Estimate freestream velocity if not provided
    if u_freestream is None:
        # Use 95th percentile to avoid spurious maxima
        u_freestream = np.percentile(vx, 95)
    
    # Avoid division by zero
    if u_freestream < 1e-6:
        u_freestream = 1.0
    
    # Normalize velocity
    u_norm = vx / u_freestream
    
    # Clip to [0, 1+] for physical meaning
    u_norm = np.clip(u_norm, -1, 2)  # Allow some negative for backflow
    
    # Displacement thickness: ∫(1 - U/U∞)dy
    integrand_delta = 1 - u_norm
    delta_star = np.trapz(integrand_delta, y)
    
    # Momentum thickness: ∫(U/U∞)(1 - U/U∞)dy
    integrand_theta = u_norm * (1 - u_norm)
    theta = np.trapz(integrand_theta, y)
    
    # Shape factor
    shape_factor = delta_star / (theta + 1e-12) if theta > 0 else np.nan
    
    # Maximum deficit depth
    deficit_depth = u_freestream - np.min(vx)
    
    return {
        'theta': abs(theta),  # Ensure positive
        'delta_star': abs(delta_star),
        'shape_factor': abs(shape_factor),
        'u_freestream': u_freestream,
        'deficit_depth': deficit_depth
    }


def compute_drag_coefficient(
    theta: float,
    chord_length: float
) -> float:
    """
    Estimate drag coefficient from momentum thickness.
    
    Using wake survey method: Cd ≈ 2θ/c
    
    Args:
        theta: Momentum thickness [same units as chord]
        chord_length: Chord length [same units as theta]
        
    Returns:
        Estimated drag coefficient (dimensionless)
    """
    if chord_length <= 0:
        return np.nan
    return 2 * theta / chord_length


def compute_mdr(
    theta_with_coating: float,
    theta_without_coating: float
) -> Dict[str, float]:
    """
    Compute Momentum Deficit Ratio (MDR) for coating comparison.
    
    MDR = (θ_sans - θ_avec) / θ_sans × 100%
    
    MDR > 0: Coating reduces drag
    MDR < 0: Coating increases drag
    
    Args:
        theta_with_coating: Momentum thickness with coating (A)
        theta_without_coating: Momentum thickness without coating (S)
        
    Returns:
        dict with:
            - 'mdr_percent': MDR as percentage
            - 'interpretation': French text interpretation
    """
    if theta_without_coating <= 0 or np.isnan(theta_without_coating):
        return {
            'mdr_percent': np.nan,
            'interpretation': "Données insuffisantes pour calculer le MDR."
        }
    
    mdr = (theta_without_coating - theta_with_coating) / theta_without_coating * 100
    
    # French interpretation
    if mdr > 10:
        interpretation = f"Réduction significative de la traînée de sillage estimée à {mdr:.1f}%. Le revêtement est efficace."
    elif mdr > 0:
        interpretation = f"Légère réduction de la traînée de sillage ({mdr:.1f}%). Effet positif modéré."
    elif mdr > -10:
        interpretation = f"Effet neutre à légèrement négatif ({mdr:.1f}%). Pas de bénéfice clair."
    else:
        interpretation = f"Augmentation de la traînée de sillage de {abs(mdr):.1f}%. Le revêtement est contre-productif à cette position."
    
    return {
        'mdr_percent': mdr,
        'interpretation': interpretation
    }


def analyze_wake_profiles(
    grid_results: dict,
    x_positions: Optional[List[float]] = None,
    n_profiles: int = 5
) -> Dict[str, Any]:
    """
    Extract and analyze multiple wake velocity profiles.
    
    Args:
        grid_results: Dictionary with 'X', 'Y', 'Vx' keys
        x_positions: Specific X positions for profiles. If None, auto-select.
        n_profiles: Number of profiles if x_positions is None
        
    Returns:
        dict with profiles data and analysis
    """
    X = grid_results['X']
    Y = grid_results['Y']
    Vx = grid_results['Vx']
    
    x_1d = X[0, :]
    y_1d = Y[:, 0]
    
    # Auto-select X positions if not provided
    if x_positions is None:
        x_min, x_max = np.nanmin(x_1d), np.nanmax(x_1d)
        margin = 0.1 * (x_max - x_min)
        x_positions = np.linspace(x_min + margin, x_max - margin, n_profiles)
    
    profiles = []
    for x_target in x_positions:
        col_idx = np.argmin(np.abs(x_1d - x_target))
        vx_profile = Vx[:, col_idx]
        
        metrics = compute_momentum_thickness(vx_profile, y_1d)
        metrics['x_position'] = x_1d[col_idx]
        metrics['profile'] = vx_profile
        metrics['y_coords'] = y_1d
        
        profiles.append(metrics)
    
    # Compute wake recovery rate (decay exponent)
    thetas = [p['theta'] for p in profiles if not np.isnan(p['theta'])]
    x_vals = [p['x_position'] for p in profiles if not np.isnan(p['theta'])]
    
    if len(thetas) >= 3:
        # Fit power law: θ ∝ x^n
        log_x = np.log(np.array(x_vals) + 1)  # +1 to avoid log(0)
        log_theta = np.log(np.array(thetas) + 1e-6)
        
        try:
            coeffs = np.polyfit(log_x, log_theta, 1)
            decay_exponent = coeffs[0]
        except:
            decay_exponent = np.nan
    else:
        decay_exponent = np.nan
    
    # Summary statistics
    theta_mean = np.nanmean(thetas) if thetas else np.nan
    shape_factors = [p['shape_factor'] for p in profiles]
    h_mean = np.nanmean(shape_factors)
    
    return {
        'profiles': profiles,
        'theta_mean': theta_mean,
        'shape_factor_mean': h_mean,
        'decay_exponent': decay_exponent,
        'x_positions': x_vals
    }


def generate_diagnostic_text(
    theta: float,
    shape_factor: float,
    backflow_fraction: float,
    q_vortex_count: int,
    anisotropy: float
) -> str:
    """
    Generate French diagnostic text based on metrics.
    
    Args:
        theta: Momentum thickness
        shape_factor: H = δ*/θ
        backflow_fraction: Fraction of domain with backflow
        q_vortex_count: Number of detected vortex centers (Q > 0)
        anisotropy: Mean anisotropy value
        
    Returns:
        French diagnostic paragraph
    """
    lines = []
    
    # Shape factor interpretation
    if shape_factor < 2.0:
        lines.append("Couche limite attachée (H < 2.0).")
    elif shape_factor < 2.5:
        lines.append("Couche limite en transition (2.0 < H < 2.5).")
    elif shape_factor < 4.0:
        lines.append("Décollement modéré détecté (H > 2.5).")
    else:
        lines.append("Décrochage sévère confirmé (H > 4.0).")
    
    # Backflow interpretation
    if backflow_fraction < 0.05:
        lines.append("Écoulement stable, reflux négligeable.")
    elif backflow_fraction < 0.15:
        lines.append(f"Zone de recirculation localisée ({backflow_fraction*100:.1f}% du domaine).")
    else:
        lines.append(f"Recirculation étendue ({backflow_fraction*100:.1f}% du domaine). Décrochage avéré.")
    
    # Vortex count
    if q_vortex_count == 0:
        lines.append("Aucun centre tourbillonnaire cohérent détecté (écoulement cisaillé).")
    elif q_vortex_count <= 3:
        lines.append(f"{q_vortex_count} structure(s) tourbillonnaire(s) identifiée(s).")
    else:
        lines.append(f"Multiples vortex détectés ({q_vortex_count}). Sillage turbulent et chaotique.")
    
    # Anisotropy
    if abs(anisotropy) < 0.2:
        lines.append("Hypothèse d'isotropie 2D validée (anisotropie < 20%).")
    else:
        direction = "Vx" if anisotropy > 0 else "Vy"
        lines.append(f"Turbulence anisotrope ({abs(anisotropy)*100:.0f}%), dominée par {direction}.")
    
    # Final verdict
    lines.append("")
    if shape_factor < 2.5 and backflow_fraction < 0.10:
        lines.append("VERDICT: Écoulement stabilisé. Revêtement efficace.")
    elif shape_factor < 4.0 and backflow_fraction < 0.20:
        lines.append("VERDICT: Décrochage partiellement contrôlé. Efficacité modérée.")
    else:
        lines.append("VERDICT: Décrochage non maîtrisé. Position critique à optimiser.")
    
    return "\n".join(lines)
