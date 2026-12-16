"""Visualisation du bloc allocation sur les 4 scenarios convenus.

Lancer :  python examples/visualiser_allocation.py
Pour chaque scenario :
    ligne 1 : les entrees (delta_G_star et M_G_star)
    ligne 2 : les 4 couples moteur tau_ij obtenus par l'optimisation
    ligne 3 : la somme des cos phi, optimisation vs repartition egale
"""
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from ezdolly.params import VehicleParams
from ezdolly.allocation import (allocation, angles_roues, vitesses_moteurs, matrice_B,
                                cos_phi_roues, repartition_egale)

p = VehicleParams()

# entrees generiques raisonnables (les memes que dans les tests)
V_M = 10 / 3.6      # 10 km/h
TAU_G = 200.0       # N.m cote roue
M_G = 300.0         # N.m
DELTA_DEG = 10.0    # deg

# 4 moteurs differents (une feuille Excel par roue, ordre FL, FR, RL, RR)
EFF = ("Efficiency Orig", "Efficiency randomly modified", "Efficiency frozen modification", "Efficiency Orig")
CAR = ("Carac Orig", "Carac randomly modified", "Carac frozen modification", "Carac Orig")

t = np.arange(0, 12, 0.05)


def scenario_trajet(t):
    """Tout droit -> entree progressive en virage gauche -> virage tenu -> sortie -> tout droit."""
    delta_deg = np.interp(t, [0, 2, 4, 7, 9, 12], [0, 0, 12, 12, 0, 0])
    return delta_deg, M_G * delta_deg / DELTA_DEG


scenarios = {
    "1. Tout droit":           (np.zeros_like(t),             np.zeros_like(t)),
    "2. Virage gauche (d>0)":  (np.full_like(t, DELTA_DEG),   np.full_like(t, M_G)),
    "3. Virage droite (d<0)":  (np.full_like(t, -DELTA_DEG),  np.full_like(t, -M_G)),
    "4. Trajet quelconque":    scenario_trajet(t),
}

fig, axes = plt.subplots(3, 4, figsize=(18, 10), sharex=True)
for col, (nom, (delta_deg, M)) in enumerate(scenarios.items()):
    tau, cos_opt, cos_egal = [], [], []
    for d_deg, m in zip(delta_deg, M):            # on appelle le bloc a chaque instant
        d = np.deg2rad(d_deg)
        omega = vitesses_moteurs(V_M, d, p)
        tau_opt = allocation(m, TAU_G, V_M, d, feuilles_efficiency=EFF, feuilles_carac=CAR)
        tau_eg = repartition_egale(matrice_B(angles_roues(d, p), p), np.array([TAU_G, m]))
        tau.append(tau_opt)
        cos_opt.append(cos_phi_roues(tau_opt, omega, EFF).sum())
        cos_egal.append(cos_phi_roues(tau_eg, omega, EFF).sum())
    tau = np.array(tau)

    # ligne 1 : entrees
    ax = axes[0, col]
    ax.plot(t, delta_deg, color="tab:blue")
    ax.set_ylabel("delta_G_star [deg]", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(t, M, color="tab:red", ls="--")
    ax2.set_ylabel("M_G_star [N.m]", color="tab:red")
    ax.set_title(nom)
    ax.grid(alpha=0.3)

    # ligne 2 : couples moteur
    ax = axes[1, col]
    for i, roue in enumerate(["FL", "FR", "RL", "RR"]):
        ax.plot(t, tau[:, i], label=roue, ls="-" if i < 2 else "--")
    ax.set_ylabel("tau_ij [N.m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # ligne 3 : somme des cos phi
    ax = axes[2, col]
    ax.plot(t, cos_opt, label="optimisation cos phi")
    ax.plot(t, cos_egal, ls="--", label="repartition egale")
    ax.set_ylabel("somme des cos phi")
    ax.set_xlabel("temps [s]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

fig.suptitle(f"Allocation de couple : max somme cos phi   (v_m = 10 km/h, tau_G = {TAU_G:.0f} N.m, 4 moteurs differents)")
fig.tight_layout()
sortie = pathlib.Path(__file__).parent / "allocation_scenarios.png"
fig.savefig(sortie, dpi=110)
print("Figure enregistree :", sortie)
plt.show()
