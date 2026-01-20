# PIV Analyzer V3 - Documentation Scientifique

## Vue d'Ensemble du Pipeline

```
CSV (VortexLab) → Streaming → Accumulateurs → Statistiques → Visualisations → Rapport
```

Le système analyse des données PIV (Particle Image Velocimetry) issues d'expériences en soufflerie sur le sillage de pales d'éoliennes.

---

## 1. `config.py` – Configuration Globale

### Rôle
Centralise les paramètres expérimentaux et numériques.

### Paramètres Clés
| Paramètre | Valeur | Justification |
|:----------|:------:|:--------------|
| `GRID_RESOLUTION` | 100×100 | Compromis résolution spatiale / coût calcul |
| `CONVERGENCE_THRESHOLD` | 0.5% | Seuil standard pour statistiques PIV |
| `SPATIAL_FILTER_RATIO` | 0.8 | Exclut les bords droits (artefacts optiques) |
| `WINDOW_SIZE` | 20 frames | Fenêtre glissante pour stabilité |

---

## 2. `utils/file_manager.py` – Gestionnaire de Fichiers

### Rôle
Crée un dossier horodaté `results/HHhMM-JJ-MM-AAAA/` pour chaque run.

### Justification
- **Traçabilité** : Chaque exécution est archivée séparément
- **Reproductibilité** : Les paramètres peuvent être associés aux résultats

### Livrable
Dossier organisé contenant tous les outputs d'une analyse.

---

## 3. `core/accumulators.py` – Accumulateurs Statistiques

### Rôle
Calcul incrémental de la moyenne et variance sans stocker toutes les données en RAM.

### Logique Mathématique : Algorithme de Welford (1962)

**Problème** : La formule classique `σ² = E[X²] - E[X]²` souffre d'instabilité numérique pour de grands échantillons.

**Solution** – Mise à jour incrémentale :

```
Pour chaque nouvelle valeur xₙ :
    δ = xₙ - μₙ₋₁
    μₙ = μₙ₋₁ + δ/n
    M₂,ₙ = M₂,ₙ₋₁ + δ × (xₙ - μₙ)

σ² = M₂ / n  (variance population)
```

**Avantage** : Complexité O(1) en mémoire, stabilité numérique garantie.

### Classes

| Classe | Description |
|:-------|:------------|
| `WelfordAccumulator` | Stats globales (Vx, Vy) |
| `GridAccumulator` | Stats spatialisées sur grille 2D |

### Livrable
Statistiques globales et cartes 2D (moyenne, std) sans explosion mémoire.

---

## 4. `core/streaming.py` – Processeur de Flux

### Rôle
Traitement séquentiel des fichiers CSV avec pattern **Load → Process → Discard**.

### Logique : Pourquoi le Streaming ?

**Contexte** : 1000 fichiers × 18,000 points × 4 colonnes = **~6-8 GB en RAM** si tout est chargé.

**Solution Streaming** :
1. Charger un fichier CSV
2. Mettre à jour les accumulateurs
3. Libérer immédiatement la mémoire

**Résultat** : RAM constante **< 200 MB**, indépendante du nombre de fichiers.

### Méthodes Clés

| Méthode | Description |
|:--------|:------------|
| `_initialize_grid_from_file()` | Extrait les bornes spatiales du premier fichier |
| `_process_single_file()` | Lit, filtre, inverse les signes, accumule |
| `process_data_stream()` | Boucle principale sur tous les CSV |
| `compute_convergence()` | Analyse la stabilisation des stats |

### Filtrage Spatial
- Conserve 80% gauche du domaine (élimine artefacts bord droit)
- Inversion de signe Vx/Vy (convention VortexLab)

### Livrable
Dictionnaires `stats` et `grid_results` prêts pour visualisation.

---

## 5. `physics/velocity.py` – Calculs de Vitesse

### Rôle
Calcul des indicateurs de turbulence à partir des statistiques de vitesse.

### Formules Mathématiques

**1. Vitesse Moyenne**
```
U = √(V̄x² + V̄y²)
```

**2. Énergie Cinétique Turbulente (TKE)**

En 3D : `k = ½(σ_u² + σ_v² + σ_w²)`

En 2D avec **hypothèse d'isotropie** (σ_w ≈ moyenne de σ_u et σ_v) :
```
k_2D ≈ 0.75 × (σ_Vx² + σ_Vy²)
```

> **Justification** : L'hypothèse d'isotropie est raisonnable dans le sillage lointain où les structures turbulentes sont bien mélangées.

**3. Intensité de Turbulence (TI)**
```
TI = √(2k/3) / U × 100%
```

### Justification Physique (VortexLab)
- **TKE élevée** → Sillage turbulent non dissipé, interactions entre pales possibles
- **TI > 100%** → Fluctuations supérieures à l'écoulement moyen (recirculation probable)

### Livrable
- `tke` : Énergie cinétique turbulente [px²/fr²]
- `TI` : Intensité de turbulence [%]

---

## 6. `physics/vorticity.py` – Calcul de Vorticité

### Rôle
Quantifier la rotation locale du fluide (détection de tourbillons).

### Formule Mathématique

Pour un écoulement 2D, la composante z de la vorticité est :
```
ωz = ∂Vy/∂x − ∂Vx/∂y
```

**Implémentation** : Différences finies centrées via `numpy.gradient`.

### Interprétation Physique (VortexLab)

| Signe de ωz | Signification |
|:-----------:|:--------------|
| ωz > 0 | Rotation antihoraire (tourbillon de bord d'attaque) |
| ωz < 0 | Rotation horaire (tourbillon de bord de fuite) |
| ωz ≈ 0 | Écoulement irrotationnel |

### Justification pour Éoliennes
- **Tourbillons marginaux** : Structures cohérentes lâchées par les extrémités de pale
- **Sillage hélicoïdal** : Signature caractéristique visible en vorticité
- **Appariement de tourbillons** : Phénomène d'instabilité détectable

### Livrable
Carte 2D `Vorticity` [1/s] avec colormap divergente (bleu/rouge).

---

## 7. `physics/backflow.py` – Analyse de Recirculation

### Rôle
Détecter et quantifier les zones de décollement (flow separation).

### Formule Mathématique

**Probabilité de Backflow par cellule** :
```
P_backflow(i,j) = N(Vx < 0) / N_total
```

Où N(Vx < 0) = nombre d'images où Vx est négatif dans cette cellule.

### Interprétation Physique

| P_backflow | Signification |
|:----------:|:--------------|
| 0-10% | Écoulement attaché stable |
| 10-50% | Intermittence (décollement partiel) |
| > 50% | Zone de recirculation établie |

### Justification pour VortexLab

- **Décollement massif** → Perte de portance, chute de performance
- **Bulbe de recirculation** → Structure de sillage proche
- **Zone de mélange** → Interface entre sillage et écoulement libre

### Méthodes Complémentaires
- `find_most_unstable_point()` : Localise le point de P_backflow max
- `compute_separation_metrics()` : Surface, centroïde de la zone décollée

### Livrable
Carte `backflow_prob` [0-100%] avec colormap séquentielle (rouge).

---

## 8. `visuals/dashboard.py` – Dashboard Principal

### Rôle
Générer un dashboard 2×2 de synthèse pour inspection rapide.

### Contenu

| Position | Graphique | Utilité |
|:--------:|:----------|:--------|
| Haut-Gauche | Convergence de V̄x | Vérifie la stabilité statistique |
| Haut-Droite | Erreur glissante | Détecte le point de convergence |
| Bas-Gauche | Carte TKE | Localise les zones turbulentes |
| Bas-Droite | Carte Vorticité | Identifie les structures tourbillonnaires |

### Livrable
`Dashboard_<config>.png` (300 dpi, publication-ready)

---

## 9. `visuals/plotting.py` – Visualisations Physiques

### Rôle
Générer des visualisations approfondies du champ de vitesse.

### Graphiques Produits

**1. Streamlines** (`_streamlines.png`)
- Lignes de courant colorées par vitesse
- **Utilité** : Visualise la topologie globale (points de stagnation, séparation)

**2. Vectors** (`_vectors.png`)
- Champ de vecteurs (quiver plot) sous-échantillonné
- **Utilité** : Direction et magnitude locales

**3. Profiles** (`_profiles.png`)
- Profils Vx(y) à différentes stations X
- **Utilité** : Épaisseur de couche limite, déficit de sillage

**4. Backflow Map** (`_backflow.png`)
- Carte de probabilité de Vx < 0
- **Utilité** : Zones de décollement

### Justification pour VortexLab
- **Profils de vitesse** → Quantifient le déficit de sillage (wake deficit)
- **Streamlines** → Révèlent le point de recollement

---

## 10. `visuals/delta_maps.py` – Cartes de Comparaison

### Rôle
Comparer deux configurations (ex: AVEC vs SANS coating alvéolé).

### Logique Mathématique

Pour deux analyses A et B alignées sur la même grille :
```
ΔVx(i,j) = Vx_A(i,j) − Vx_B(i,j)
ΔSpeed = |V_A| − |V_B|
ΔTKE = TKE_A − TKE_B
```

Si grilles différentes → **Interpolation bilinéaire** via `scipy.RegularGridInterpolator`.

### Interprétation

| Delta | > 0 | < 0 |
|:------|:---:|:---:|
| ΔVx | Accélération (A plus rapide) | Décélération |
| ΔTKE | A plus turbulent | B plus turbulent |

### Justification pour VortexLab
- **Impact du coating** → ΔVx positif = réduction de traînée
- **Modification du sillage** → ΔTKE révèle si le coating réduit la turbulence

### Livrable
`DeltaMap_A_vs_B.png` avec colormaps divergentes

---

## 11. `main.py` – Orchestrateur Principal

### Rôle
Point d'entrée CLI qui coordonne tout le pipeline.

### Séquence d'Exécution

```
1. Création dossier horodaté (file_manager)
2. Streaming des CSV (core/streaming)
3. Calcul convergence (core/streaming)
4. Génération dashboard (visuals/dashboard)
5. Génération plots physiques (visuals/plotting)
6. Génération rapport texte
```

### Interface CLI

```bash
python main.py csv/S+1                     # Analyse simple
python main.py csv/A+1 csv/S+1 --compare   # Avec delta map
python main.py csv/A+1 -t 0.3 -w 30        # Custom params
```

### Livrable
Dossier complet dans `results/HHhMM-JJ-MM-AAAA/` avec :
- 1 Dashboard
- 4 Physics plots
- 1 Report texte

---

## Synthèse : Liste des Tâches Scientifiques

### A. Traitements Statistiques
| Tâche | Formule/Méthode | Statut |
|:------|:----------------|:------:|
| Moyenne incrémentale | Welford (1962) | ✅ |
| Variance incrémentale | Chan parallel merge | ✅ |
| Convergence statistique | Erreur relative glissante | ✅ |

### B. Calculs Physiques
| Tâche | Formule | Statut |
|:------|:--------|:------:|
| TKE 2D | k = 0.75(σ_Vx² + σ_Vy²) | ✅ |
| Intensité Turbulence | TI = √(2k/3)/U | ✅ |
| Vorticité | ωz = ∂Vy/∂x − ∂Vx/∂y | ✅ |
| Probabilité Backflow | P = N(Vx<0)/N | ✅ |

### C. Visualisations
| Tâche | Type | Statut |
|:------|:-----|:------:|
| Dashboard convergence | 2×2 subplot | ✅ |
| Streamlines | Lignes de courant | ✅ |
| Champ de vecteurs | Quiver plot | ✅ |
| Profils de vitesse | Vx(y) multi-stations | ✅ |
| Carte backflow | Heatmap | ✅ |
| Delta maps | Comparaison A-B | ✅ |

### D. Questions Ouvertes pour Discussion

1. **Hypothèse d'isotropie (k_2D)** : Est-elle valide dans le sillage proche ?
2. **Seuil de convergence (0.5%)** : Adapté aux conditions VortexLab ?
3. **Filtre spatial (80%)** : Faut-il ajuster selon la configuration ?
4. **Métrique de comparaison** : ΔTKE ou ΔBackflow plus pertinent ?
