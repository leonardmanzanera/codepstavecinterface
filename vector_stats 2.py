import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import glob

# ========================= CONFIGURATION =========================
folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csv")
file_pattern = "*.csv"
convergence_threshold = 0.5  # % d'écart par rapport à la valeur finale
# =================================================================

file_list = sorted(glob.glob(os.path.join(folder_path, file_pattern)))
print(f"Nombre de fichiers trouvés : {len(file_list)}")

# Gestion si aucun fichier n'est trouvé
if len(file_list) == 0:
    print("Aucun fichier CSV trouvé avec le motif :", file_pattern)
    print("Vérifiez le dossier 'csv/' et adaptez le motif si nécessaire.")
    # Écriture d'un fichier vide de sortie pour garder le comportement attendu
    results = pd.DataFrame(columns=['n_images','mean_vx','mean_vy','std_vx','std_vy','TI_%','rel_error_%'])
    results.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "convergence_FINALE.csv"), index=False)
    raise SystemExit(1)

# PHASE 1 : Calcul de la moyenne finale (1000 images)
sum_vx = sum_vy = sum_vx2 = sum_vy2 = total_points = 0
for file_path in file_list:
    df = pd.read_csv(file_path, sep=';', skiprows=1, header=None)
    df.columns = ['x', 'y', 'vx', 'vy']
    
    # 1. FILTRAGE SPATIAL
    x_min = df['x'].min()
    x_max = df['x'].max()
    limit_x = x_min + 0.8 * (x_max - x_min)
    df = df[df['x'] <= limit_x]

    # 2. INVERSION DES SIGNES
    vx = -df['vx'].astype(float).values
    vy = -df['vy'].astype(float).values
    
    n_pts = len(vx)
    sum_vx += np.sum(vx)
    sum_vy += np.sum(vy)
    sum_vx2 += np.sum(vx**2)
    sum_vy2 += np.sum(vy**2)
    total_points += n_pts

final_mean_vx = sum_vx / total_points
final_mean_vy = sum_vy / total_points
final_std_vx = np.sqrt(sum_vx2 / total_points - final_mean_vx**2)
final_std_vy = np.sqrt(sum_vy2 / total_points - final_mean_vy**2)
final_U = np.sqrt(final_mean_vx**2 + final_mean_vy**2)
final_TI = np.sqrt(final_std_vx**2 + final_std_vy**2) / (final_U + 1e-12) * 100

print(f"\nValeur FINALE (1000 images) : Vx moy = {final_mean_vx:.6f} | TI = {final_TI:.2f}%")

# PHASE 2 : Calcul progressif + stockage
sum_vx = sum_vy = sum_vx2 = sum_vy2 = total_points = 0
n_images = []
mean_vx_list, mean_vy_list = [], []
std_vx_list, std_vy_list = [], []
ti_list, rel_error_list = [], []

converged_index = None

for i, file_path in enumerate(file_list):
    df = pd.read_csv(file_path, sep=';', skiprows=1, header=None)
    df.columns = ['x', 'y', 'vx', 'vy']
    
    # 1. FILTRAGE SPATIAL : Retirer les 20% à droite
    x_min = df['x'].min()
    x_max = df['x'].max()
    limit_x = x_min + 0.8 * (x_max - x_min)
    df = df[df['x'] <= limit_x]

    # 2. INVERSION DES SIGNES
    vx = -df['vx'].astype(float).values
    vy = -df['vy'].astype(float).values
    
    n_pts = len(vx)
    
    sum_vx += np.sum(vx)
    sum_vy += np.sum(vy)
    sum_vx2 += np.sum(vx**2)
    sum_vy2 += np.sum(vy**2)
    total_points += n_pts
    
    current_mean_vx = sum_vx / total_points
    current_mean_vy = sum_vy / total_points
    current_std_vx = np.sqrt(sum_vx2 / total_points - current_mean_vx**2)
    current_std_vy = np.sqrt(sum_vy2 / total_points - current_mean_vy**2)
    U_mean = np.sqrt(current_mean_vx**2 + current_mean_vy**2)
    TI = np.sqrt(current_std_vx**2 + current_std_vy**2) / (U_mean + 1e-12) * 100
    rel_error = abs((current_mean_vx - final_mean_vx) / final_mean_vx) * 100 if final_mean_vx != 0 else 999
    
    n_images.append(i+1)
    mean_vx_list.append(current_mean_vx)
    mean_vy_list.append(current_mean_vy)
    std_vx_list.append(current_std_vx)
    std_vy_list.append(current_std_vy)
    ti_list.append(TI)
    rel_error_list.append(rel_error)
    
    # Détection de la convergence
    if rel_error < convergence_threshold and converged_index is None:
        converged_index = i + 1

    if (i+1) % 100 == 0:
        status = "CONVERGÉ !" if rel_error < convergence_threshold else ""
        print(f"Image {i+1:4d} | Vx moy = {current_mean_vx:8.6f} | Écart = {rel_error:6.3f}% {status}")

# === DÉTECTION FINALE DE LA CONVERGENCE ===
if converged_index is None:
    # Si jamais pas trouvé, on prend le premier point sous 0.5%
    for idx, err in enumerate(rel_error_list):
        if err < convergence_threshold:
            converged_index = idx + 1
            break
    if converged_index is None:
        converged_index = len(file_list)
        print(f"Aucune convergence à {convergence_threshold}%, on prend 1000 images.")

print(f"\nCONVERGENCE À {convergence_threshold}% : IMAGE N°{converged_index}")

# === ANALYSE STATISTIQUE COMPARÉE (APRÈS LA BOUCLE) ===
conv_idx = converged_index - 1
conv_mean_vx = mean_vx_list[conv_idx]
conv_mean_vy = mean_vy_list[conv_idx]
conv_std_vx = std_vx_list[conv_idx]
conv_std_vy = std_vy_list[conv_idx]
conv_U = np.sqrt(conv_mean_vx**2 + conv_mean_vy**2)
conv_TI = ti_list[conv_idx]

print("\n" + "="*70)
print("        ANALYSE STATISTIQUE COMPARÉE : 419 vs 1000 IMAGES")
print("="*70)
print(f"{'Paramètre':<30} {'419 images':>15} {'1000 images':>15} {'Écart relatif'}")
print(f"{'─'*30} {'─'*15} {'─'*15} {'─'*15}")
print(f"Vx moyen (pixel/fr)          : {conv_mean_vx:15.6f} {final_mean_vx:15.6f} {abs(conv_mean_vx - final_mean_vx)/abs(final_mean_vx)*100:8.3f}%")
print(f"Vy moyen (pixel/fr)          : {conv_mean_vy:15.6f} {final_mean_vy:15.6f} {abs(conv_mean_vy - final_mean_vy)/abs(final_mean_vy)*100:8.3f}%")
print(f"Écart-type Vx                : {conv_std_vx:15.6f} {final_std_vx:15.6f} {abs(conv_std_vx - final_std_vx)/final_std_vx*100:8.3f}%")
print(f"Écart-type Vy                : {conv_std_vy:15.6f} {final_std_vy:15.6f} {abs(conv_std_vy - final_std_vy)/final_std_vy*100:8.3f}%")
print(f"Vitesse moyenne (U)          : {conv_U:15.6f} {final_U:15.6f} {abs(conv_U - final_U)/final_U*100:8.3f}%")
print(f"Intensité turbulence (TI %)  : {conv_TI:15.3f} {final_TI:15.3f} {abs(conv_TI - final_TI)/final_TI*100:8.3f}%")

# === GRAPHIQUES AMÉLIORÉS ===
import matplotlib.patches as patches

plt.style.use('bmh') # Style plus propre (ou 'seaborn-v0_8' si dispo)
fig = plt.figure(figsize=(16, 12))

# 1. Vitesse Moyenne
ax1 = plt.subplot(2, 2, 1)
ax1.plot(n_images, mean_vx_list, 'b-', linewidth=1.5, label='Vx moyen (inv)')
ax1.plot(n_images, mean_vy_list, 'r-', linewidth=1.5, label='Vy moyen (inv)')
ax1.axvline(converged_index, color='k', linestyle='--', alpha=0.7, label=f'Convergence n={converged_index}')
ax1.axhline(final_mean_vx, color='b', linestyle=':', alpha=0.5)
ax1.axhline(final_mean_vy, color='r', linestyle=':', alpha=0.5)
ax1.set_xlabel("Nombre d'images")
ax1.set_ylabel("Vitesse moyenne [px/fr]")
ax1.set_title("Vitesse Moyenne Cumulée", fontsize=14, fontweight='bold')
ax1.legend(loc='best')
ax1.grid(True, linestyle='--', alpha=0.6)

# WATERMARK / RÉSUMÉ SUR LE GRAPHIQUE 1
textstr = '\n'.join((
    r'$\mathbf{RÉSULTATS FINAUX}$',
    f'Vx moy = {final_mean_vx:.4f} px/fr',
    f'Vy moy = {final_mean_vy:.4f} px/fr',
    f'TI final = {final_TI:.2f} %',
    f'Conv. à {convergence_threshold}% : Img {converged_index}'
))
props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=11,
        verticalalignment='top', bbox=props)

# 2. Fluctuations (Écart-type)
ax2 = plt.subplot(2, 2, 2)
ax2.plot(n_images, std_vx_list, 'b-', label=r'$\sigma_{Vx}$')
ax2.plot(n_images, std_vy_list, 'r-', label=r'$\sigma_{Vy}$')
ax2.axvline(converged_index, color='k', linestyle='--', alpha=0.7)
ax2.set_xlabel("Nombre d'images")
ax2.set_ylabel("Écart-type [px/fr]")
ax2.set_title("Stabilité des Fluctuations", fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)

# 3. Intensité de Turbulence
ax3 = plt.subplot(2, 2, 3)
ax3.plot(n_images, ti_list, 'g-', linewidth=2, label='TI par image')
ax3.axvline(converged_index, color='k', linestyle='--', alpha=0.7)
ax3.axhline(final_TI, color='darkgreen', linestyle=':', linewidth=2, label=f'Final = {final_TI:.2f}%')
ax3.set_xlabel("Nombre d'images")
ax3.set_ylabel("TI [%]")
ax3.set_title("Convergence de la Turbulence (TI)", fontsize=14, fontweight='bold')
ax3.legend()
ax3.grid(True, linestyle='--', alpha=0.6)

# 4. Erreur Relative
ax4 = plt.subplot(2, 2, 4)
ax4.semilogy(n_images, rel_error_list, 'm.-', markersize=3, linewidth=1, label='Erreur relative Vx')
ax4.axhline(convergence_threshold, color='red', linestyle='--', linewidth=2, label=f'Seuil {convergence_threshold}%')
ax4.axvline(converged_index, color='k', linestyle='--', label=f'Convergence')
ax4.set_xlabel("Nombre d'images")
ax4.set_ylabel("Erreur relative [%] (log)")
ax4.set_title(f"Critère de Convergence (< {convergence_threshold}%)", fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(True, which="both", ls="--", alpha=0.6)

plt.tight_layout()
plt.suptitle(f"Analyse de Convergence PIV - {len(file_list)} Images (Filtré 80% gauche)", fontsize=16, y=0.99)
plt.show()

# Sauvegarde
results = pd.DataFrame({
    'n_images': n_images,
    'mean_vx': mean_vx_list,
    'mean_vy': mean_vy_list,
    'std_vx': std_vx_list,
    'std_vy': std_vy_list,
    'TI_%': ti_list,
    'rel_error_%': rel_error_list
})
results.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "convergence_FINALE.csv"), index=False)
print(f"\nFichier Excel : {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'convergence_FINALE.csv')}")