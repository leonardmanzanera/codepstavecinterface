# PIV Analyzer V2 - Technical Audit Report

**Date**: 2026-01-08  
**Version**: V2 (Streaming Architecture)  
**Author**: Antigravity AI  

---

## 1. Architecture de Streaming

### 1.1 Abandon de `df_all`

**Avant (V1)**: Toutes les données PIV étaient chargées dans un unique `pd.DataFrame` global (`df_all`), consommant ~6-8 GB de RAM pour 1000 fichiers.

**Maintenant (V2)**: Le pattern **"Load → Process → Discard"** est appliqué. Chaque fichier CSV est:
1. Lu individuellement via `pd.read_csv()`
2. Traité (filtrage spatial, inversion de signe)
3. Injecté dans les accumulateurs incrémentaux
4. **Immédiatement libéré** (le `DataFrame` sort du scope)

```python
# Extrait de _process_single_file() - L286-346
df = pd.read_csv(file_path, sep=';', skiprows=1, header=None)
# ... traitement ...
self.acc_vx.update_batch(vx)  # Accumulation
# df est GC après return
```

### 1.2 Algorithme de Welford (L30-97)

L'algorithme de Welford (1962) calcule la moyenne et la variance en **une seule passe** avec une stabilité numérique supérieure à la formule classique σ² = E[X²] - E[X]².

**Formules d'update incrémental**:
- mean_n = mean_{n-1} + (x_n - mean_{n-1}) / n
- M2_n = M2_{n-1} + (x_n - mean_{n-1})(x_n - mean_n)
- variance = M2 / n

**Implémentation** (`WelfordAccumulator`):
- `update(x)`: Update point par point (L49-57)
- `update_batch(values)`: Fusion par l'algorithme de **Chan** pour les grands tableaux (L59-84)

---

## 2. Pipeline de Données & Mémoire

### 2.1 Gain RAM Théorique

| Métrique | V1 (DataFrame global) | V2 (Streaming) |
|:---------|:---------------------|:---------------|
| RAM Peak | ~6-8 GB | **< 200 MB** |
| Complexité mémoire | O(N × M) | **O(M + G²)** |

Où N = nombre de fichiers, M = points par fichier, G = résolution grille (100×100).

**Explication**: En V2, seuls sont stockés en mémoire:
- Accumulateurs scalaires (n, mean, M2): **24 bytes** chacun
- Grille 100×100 avec 6 tableaux: **480 KB**

### 2.2 Initialisation de la Grille (L255-284)

La grille est initialisée **à partir du premier fichier uniquement**:
1. Lecture du premier CSV
2. Extraction des bornes spatiales (x_min, x_max, y_min, y_max)
3. Application du filtre spatial (80% gauche)
4. Création de `np.linspace` pour les edges
5. Instanciation de `GridAccumulator`

---

## 3. Indicateurs Physiques Avancés

### 3.1 Vorticité ωz (L435-443)

La vorticité est calculée comme le rotationnel du champ de vitesse 2D:

**ωz = ∂Vy/∂x - ∂Vx/∂y**

**Implémentation**: Utilisation de `np.gradient` pour approximation par différences finies centrées.

### 3.2 Probabilité de Backflow (L118-119, 143-145, 170-171)

**P_backflow(i,j) = count(Vx < 0) / count_total**

**Accumulation incrémentale** dans `GridAccumulator`:
```python
backflow_mask = vx_valid < 0
np.add.at(self.backflow_count, (iy[backflow_mask], ix[backflow_mask]), 1)
```

### 3.3 TKE et Intensité de Turbulence (L399-403)

**TKE (Turbulent Kinetic Energy)** - Approximation 2D avec hypothèse d'isotropie:
- k_2D ≈ 0.75 × (σ_Vx² + σ_Vy²)

**Intensité de Turbulence**:
- TI = sqrt(2/3 × k) / U_mean × 100%

---

## 4. Module de Comparaison (Delta Maps) - L650-729

### 4.1 Logique de `compare_with()`

**Entrées**: Deux instances `PIVAnalyzerV2` déjà traitées (self = A, other = S).

**Algorithme**:
1. **Vérification d'alignement des grilles** (L674-677)
2. Si alignées → soustraction directe
3. Si différentes → **interpolation bilinéaire** via `scipy.interpolate.RegularGridInterpolator`
4. Calcul des deltas: ΔVx, ΔVy, ΔSpeed, ΔTKE

**Sorties**: `{'X', 'Y', 'Delta_Vx', 'Delta_Vy', 'Delta_Speed', 'Delta_TKE'}`

---

## 5. Entrées/Sorties (I/O)

### 5.1 Fichiers d'Entrée

| Type | Format | Description |
|:-----|:-------|:------------|
| CSV PIV | `;`-separated, 4 colonnes | x, y, vx, vy (skip row 1) |
| Dossiers | `[A|S][+|-]N` | Coating + Position axe |

### 5.2 Fichiers Générés

| Fichier | Méthode | Contenu |
|:--------|:--------|:--------|
| `Dashboard_*.png` | `plot_dashboard()` | Convergence, Erreur, TKE Map, Vorticity |
| `*_streamlines.png` | `plot_extended_physics()` | Topologie d'écoulement |
| `*_vectors.png` | `plot_extended_physics()` | Champ de vecteurs vitesse |
| `*_profiles.png` | `plot_extended_physics()` | Profils Vx(y) à différentes stations |
| `*_backflow.png` | `plot_extended_physics()` | Carte de probabilité de décollement |
| `DeltaMap_*.png` | `final_comparison.py` | ΔVx, ΔSpeed, ΔTKE, ΔBackflow |
| `Report_*.txt` | `final_comparison.py` | Synthèse TKE + Backflow par position |
| `batch_summary_results.csv` | `batch_runner.py` | Tableau récapitulatif toutes configs |

---

## 6. Conclusion de l'Expert

### 6.1 Robustesse Actuelle

| Critère | Évaluation | Commentaire |
|:--------|:-----------|:------------|
| **Stabilité numérique** | ✅ Excellente | Welford + Chan évitent les erreurs d'arrondi |
| **Gestion mémoire** | ✅ Optimale | Streaming → RAM constante |
| **Extensibilité** | ✅ Bonne | Classes modulaires, méthodes découplées |
| **Robustesse I/O** | ⚠️ Moyenne | Pas de validation forte du format CSV |
| **Tests unitaires** | ⚠️ Partiels | `test_regression.py` présent mais limité |
| **Documentation** | ✅ Bonne | Docstrings et commentaires présents |

### 6.2 Optimisations Possibles (Non Critiques)

1. **Parallélisation**: `ProcessPoolExecutor` pour traiter plusieurs fichiers simultanément.
2. **Cache Grille**: Sérialisation pickle des `grid_results` pour éviter le recalcul.
3. **Validation CSV**: Schema validation avec `pandera` ou checks manuels.
4. **GPU Acceleration**: `CuPy` pour les grandes grilles.

### 6.3 Verdict Final

> **✅ Production Ready**  
> Le code est prêt pour une utilisation en production dans le cadre du projet VortexLab. Les optimisations restantes sont des améliorations de confort, non des correctifs critiques.

---

*Rapport généré automatiquement par Antigravity AI*
