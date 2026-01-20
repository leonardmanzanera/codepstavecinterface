# Audit Complet du Projet PIV Analyzer V3
> Généré le 20/01/2026

---

## 1. Vue d'Ensemble du Projet

### Objectif
Ce projet est un **analyseur de données PIV (Particle Image Velocimetry)** développé pour l'étude du sillage de pales d'éoliennes en soufflerie (VortexLab). Il permet d'analyser des milliers de fichiers CSV de mesures de vitesse et de générer des visualisations scientifiques et des rapports techniques.

### Domaine d'Application
- **Recherche en mécanique des fluides**
- **Optimisation de pales d'éoliennes**
- **Comparaison de revêtements (avec/sans coating alvéolé)**

---

## 2. Architecture du Projet

```
pst python avec 4/
├── main.py                    # Point d'entrée principal (CLI)
├── config.py                  # Configuration globale
├── piv_analyzer.py            # Analyseur V1 (legacy)
├── piv_analyzer_v2.py         # Analyseur V2 (1034 lignes)
├── analyze_v4.py              # Analyseur V4 avancé
├── analyze_v4_pro.py          # Analyseur V4 PRO
├── final_comparison.py        # Comparaison A vs S
├── batch_runner.py            # Exécution en lot
│
├── core/                      # Moteur de calcul
│   ├── accumulators.py        # Welford & Grid accumulators
│   └── streaming.py           # Traitement streaming des CSV
│
├── physics/                   # Calculs physiques
│   ├── velocity.py            # TKE, Intensité de turbulence
│   ├── vorticity.py           # Calcul de vorticité (ωz)
│   ├── backflow.py            # Analyse de recirculation
│   ├── advanced_metrics.py    # Q-Criterion, anisotropie
│   └── performance_kpi.py     # Épaisseurs, traînée, MDR
│
├── visuals/                   # Visualisations
│   ├── dashboard.py           # Dashboard 2x2 principal
│   ├── plotting.py            # Streamlines, vecteurs, profils
│   ├── delta_maps.py          # Cartes de comparaison A-B
│   ├── plotting_pro.py        # Visualisations avancées V4
│   ├── annotations.py         # Annotations scientifiques
│   └── style.py               # Styles graphiques
│
├── utils/                     # Utilitaires
│   └── file_manager.py        # Création de dossiers horodatés
│
├── csv/                       # Données d'entrée (~9000 fichiers)
└── results/                   # Sorties générées
```

---

## 3. Fonctionnement du Pipeline

### Étape 1 : Chargement des Données (Streaming)
Le système utilise un **pattern streaming** pour traiter les fichiers CSV un par un :

```
CSV (VortexLab) → Streaming → Accumulateurs → Statistiques → Visualisations → Rapport
```

**Avantage** : RAM constante < 200 MB même avec 9000 fichiers.

### Étape 2 : Calculs Statistiques Incrémentaux
Utilise l'**algorithme de Welford (1962)** pour calculer moyenne et variance sans stocker toutes les données :

```
Pour chaque nouvelle valeur xₙ :
    δ = xₙ - μₙ₋₁
    μₙ = μₙ₋₁ + δ/n
    M₂,ₙ = M₂,ₙ₋₁ + δ × (xₙ - μₙ)
```

### Étape 3 : Calculs Physiques
| Métrique | Formule | Module |
|:---------|:--------|:-------|
| Vitesse moyenne | `U = √(Vx² + Vy²)` | `physics/velocity.py` |
| TKE (2D) | `k ≈ 0.75 × (σ_Vx² + σ_Vy²)` | `physics/velocity.py` |
| Intensité Turbulence | `TI = √(2k/3) / U × 100%` | `physics/velocity.py` |
| Vorticité | `ωz = ∂Vy/∂x − ∂Vx/∂y` | `physics/vorticity.py` |
| Probabilité Backflow | `P = N(Vx<0) / N_total` | `physics/backflow.py` |
| Q-Criterion | `Q = ½(|Ω|² - |S|²)` | `physics/advanced_metrics.py` |
| Épaisseur de quantité de mouvement | `θ = ∫(U/U∞)(1 - U/U∞)dy` | `physics/performance_kpi.py` |

### Étape 4 : Génération des Visualisations
- **Dashboard principal** : Convergence + TKE + Vorticité
- **Plots physiques** : Streamlines, vecteurs, profils, backflow
- **Delta Maps** : Comparaison entre configurations

---

## 4. Modules Clés et leur Rôle

### `main.py` - Orchestrateur Principal (338 lignes)
- **Classe `PIVAnalyzerV3`** : Contrôleur principal du pipeline
- **Fonction `compare_analyses()`** : Compare deux analyses et génère les delta maps
- **Interface CLI** avec argparse

**Utilisation** :
```bash
python main.py csv/A+1                     # Analyse simple
python main.py csv/A+1 csv/S+1 --compare   # Avec comparaison
python main.py csv/A+1 -t 0.3 -w 30        # Paramètres custom
```

### `core/streaming.py` - Processeur de Flux (361 lignes)
- **Classe `PIVStreamProcessor`** : Lit les CSV un par un
- Filtre spatial (80% gauche du domaine)
- Inversion de signe Vx/Vy (convention VortexLab)
- Analyse de convergence avec fenêtre glissante

### `core/accumulators.py` - Accumulateurs Statistiques (231 lignes)
- **`WelfordAccumulator`** : Stats globales incrémentales
- **`GridAccumulator`** : Stats sur grille 2D spatiale

### `physics/velocity.py` - Calculs de Vitesse (109 lignes)
- `compute_mean_speed()` : Magnitude de vitesse
- `compute_tke()` : Énergie cinétique turbulente
- `compute_turbulence_intensity()` : Intensité de turbulence

### `physics/vorticity.py` - Vorticité (94 lignes)
- `compute_vorticity()` : Rotation locale du fluide
- `find_vortex_cores()` : Détection des cœurs de tourbillons

### `physics/backflow.py` - Recirculation (140 lignes)
- `compute_backflow_probability()` : Probabilité de flux inversé
- `find_most_unstable_point()` : Point le plus instable
- `compute_separation_metrics()` : Surface décollée

### `physics/advanced_metrics.py` - Métriques Avancées V4 (264 lignes)
- `compute_q_criterion()` : Identification des vortex (Q > 0)
- `find_vortex_centers()` : Localisation des centres
- `compute_anisotropy_metrics()` : Validation de l'hypothèse d'isotropie

### `physics/performance_kpi.py` - KPIs de Performance V4 (297 lignes)
- `compute_momentum_thickness()` : Épaisseurs δ* et θ
- `compute_drag_coefficient()` : Estimation de traînée (Cd ≈ 2θ/c)
- `compute_mdr()` : Momentum Deficit Ratio (comparaison coating)
- `generate_diagnostic_text()` : Texte de diagnostic en français

### `visuals/dashboard.py` - Dashboard (207 lignes)
- `plot_main_dashboard()` : Dashboard 2×2 (convergence, TKE, vorticité)
- `plot_advanced_diagnostics()` : Diagnostics avancés

### `visuals/plotting.py` - Visualisations Physiques (230 lignes)
- `plot_streamlines()` : Lignes de courant
- `plot_velocity_vectors()` : Champ de vecteurs (quiver)
- `plot_velocity_profiles()` : Profils Vx(y)
- `plot_backflow_map()` : Carte de backflow

### `visuals/delta_maps.py` - Comparaison (234 lignes)
- `compute_delta_fields()` : Calcul des différences A-B
- `plot_delta_map()` : Visualisation des deltas
- `plot_full_delta_comparison()` : Comparaison complète 2×2

---

## 5. Configuration (`config.py`)

| Paramètre | Valeur | Description |
|:----------|:------:|:------------|
| `CONVERGENCE_THRESHOLD` | 0.5% | Seuil d'erreur pour convergence |
| `WINDOW_SIZE` | 20 frames | Fenêtre glissante |
| `GRID_RESOLUTION` | 100×100 | Résolution de la grille |
| `SPATIAL_FILTER_RATIO` | 0.8 | Conserve 80% gauche |
| `PLOT_DPI` | 300 | Résolution des images |

---

## 6. Flux de Données

```mermaid
graph TD
    A[CSV Files] -->|streaming| B[PIVStreamProcessor]
    B -->|inline update| C[WelfordAccumulator]
    B -->|spatial binning| D[GridAccumulator]
    C --> E[Global Stats]
    D --> F[Grid Results]
    E --> G[Physics Calculations]
    F --> G
    G --> H[TKE, Vorticity, Backflow]
    H --> I[Dashboard]
    H --> J[Physics Plots]
    H --> K[Report.txt]
```

---

## 7. Dépendances Python

| Package | Usage |
|:--------|:------|
| `numpy` | Calculs numériques |
| `pandas` | Lecture des CSV |
| `matplotlib` | Visualisations |
| `seaborn` | Styling (optionnel) |
| `scipy` | Interpolation pour delta maps |

---

## 8. Points Forts du Projet

1. **Architecture Streaming** : Consommation mémoire constante, indépendante du nombre de fichiers
2. **Stabilité Numérique** : Algorithme de Welford pour éviter les erreurs d'arrondi
3. **Modularité** : Séparation claire entre core, physics, visuals, utils
4. **Documentation Intégrée** : Docstrings complètes avec formules mathématiques
5. **Qualité Publication** : Sorties 300 DPI prêtes pour publication
6. **Évolutivité** : Structure V2/V3/V4 permettant des mises à jour incrémentales

---

## 9. Points d'Amélioration Potentiels

1. **Tests Unitaires** : Le fichier `test_regression.py` existe mais pourrait être étendu
2. **Parallélisation** : Le traitement est séquentiel, possibilité de paralléliser
3. **Cache** : Pas de mise en cache des résultats intermédiaires
4. **GUI** : Interface en ligne de commande uniquement
5. **Documentation API** : Pas de documentation Sphinx générée

---

## 10. Comment Utiliser le Projet

### Analyse Simple
```bash
cd /Users/leonardmanzanera/Desktop/PST/pst\ python\ avec\ 4
python main.py csv/A+1
```

### Comparaison de Deux Configurations
```bash
python main.py csv/A+1 csv/S+1 --compare
```

### Analyse avec Paramètres Personnalisés
```bash
python main.py csv/A+1 -t 0.3 -w 30 -g 150 -o results/custom/
```

### Analyse V4 Avancée
```bash
python analyze_v4.py csv/A+1 --enable-q-criterion --generate-kpi
```

---

## 11. Sorties Générées

Pour chaque analyse, le système génère dans `results/HHhMM-JJ-MM-AAAA/` :

| Fichier | Description |
|:--------|:------------|
| `Dashboard_<config>.png` | Dashboard 2×2 principal |
| `Physics_streamlines.png` | Lignes de courant |
| `Physics_vectors.png` | Champ de vecteurs |
| `Physics_profiles.png` | Profils de vitesse |
| `Physics_backflow.png` | Carte de backflow |
| `Report.txt` | Rapport technique texte |
| `DeltaMap_A_vs_B.png` | Comparaison (si --compare) |

---

## 12. Conclusion

Ce projet est un **outil d'analyse PIV professionnel** bien structuré, optimisé pour le traitement de grandes quantités de données et la génération de visualisations scientifiques de haute qualité. L'architecture modulaire permet une maintenance aisée et des extensions futures (comme les métriques V4 avancées déjà implémentées).

---

*Audit réalisé par analyse statique du code source.*
