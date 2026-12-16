"""Visualisation du bloc allocation sur les 4 scenarios convenus.

Lancer :  python examples/visualiser_allocation.py
Pour chaque scenario :
    ligne 1 : les entrees (delta_G_star, M_G_star et tau_G)
    ligne 2 : les 4 couples moteur tau_ij choisis par le bloc (zone grisee = des moteurs sont en standby, couple 0)
    ligne 3 : cos phi moyen des moteurs actifs, bloc vs repartition egale sur 4 moteurs
"""
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from ezdolly.params import VehicleParams
from ezdolly.double_ackermann import wheel_angles
from ezdolly.allocation import (allocation_avec_mode, vitesses_moteurs, matrice_B,
                                cos_phi_roues, cos_phi_moyen_actifs, repartition_egale)

p = VehicleParams()

# entrees generiques raisonnables (les memes que dans les tests)
V_M = 10 / 3.6      # 10 km/h
TAU_G = 200.0       # N.m cote roue (vitesse stabilisee : resistance au roulement)
M_G = 300.0         # N.m
DELTA_DEG = 10.0    # deg

t = np.arange(0, 12, 0.05)
constant = np.ones_like(t)


def scenario_trajet(t):
    """Demarrage (forte acceleration) -> tout droit -> entree progressive en virage gauche -> virage tenu
    -> sortie -> tout droit."""
    delta_deg = np.interp(t, [0, 2, 4, 7, 9, 12], [0, 0, 12, 12, 0, 0])
    tau_G = np.interp(t, [0, 1.5, 2.5, 12], [2500, 2500, TAU_G, TAU_G])    # acceleration puis vitesse stable
    return delta_deg, M_G * delta_deg / DELTA_DEG, tau_G


scenarios = {
    "1. Tout droit":           (0 * constant,          0 * constant,     TAU_G * constant),
    "2. Virage gauche (d>0)":  (DELTA_DEG * constant,  M_G * constant,   TAU_G * constant),
    "3. Virage droite (d<0)":  (-DELTA_DEG * constant, -M_G * constant,  TAU_G * constant),
    "4. Trajet quelconque":    scenario_trajet(t),
}

fig, axes = plt.subplots(3, 4, figsize=(18, 10), sharex=True)
for col, (nom, (delta_deg, M, tau_G)) in enumerate(scenarios.items()):
    tau, standby, cos_bloc, cos_egal = [], [], [], []
    for d_deg, m, tg in zip(delta_deg, M, tau_G):              # on appelle le bloc a chaque instant
        d = np.deg2rad(d_deg)
        omega = vitesses_moteurs(V_M, d, p)
        tau_ij, mode = allocation_avec_mode(m, tg, V_M, d)
        tau_eg = repartition_egale(matrice_B(np.array(wheel_angles(d, p)), p), np.array([tg, m]))
        tau.append(tau_ij)
        standby.append(mode != "4 moteurs")
        cos_bloc.append(cos_phi_moyen_actifs(tau_ij, omega, ("Efficiency Orig",) * 4))
        cos_egal.append(cos_phi_roues(tau_eg, omega).mean())
    tau, standby = np.array(tau), np.array(standby)

    # ligne 1 : entrees
    ax = axes[0, col]
    ax.plot(t, delta_deg, color="tab:blue", label="delta_G_star [deg]")
    ax.plot(t, tau_G / 100, color="tab:green", ls=":", label="tau_G / 100 [N.m]")
    ax.set_ylabel("delta_G_star [deg]")
    ax.legend(fontsize=8, loc="upper right")
    ax2 = ax.twinx()
    ax2.plot(t, M, color="tab:red", ls="--")
    ax2.set_ylabel("M_G_star [N.m]", color="tab:red")
    ax.set_title(nom)
    ax.grid(alpha=0.3)

    # ligne 2 : couples moteur, zone grisee = des moteurs en standby (traction, propulsion...)
    ax = axes[1, col]
    ax.fill_between(t, 0, 1, where=standby, color="grey", alpha=0.15,
                    transform=ax.get_xaxis_transform(), label="moteurs en standby")
    for i, roue in enumerate(["FL", "FR", "RL", "RR"]):
        ax.plot(t, tau[:, i], label=roue, ls="-" if i < 2 else "--")
    ax.set_ylabel("tau_ij [N.m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # ligne 3 : cos phi moyen
    ax = axes[2, col]
    ax.plot(t, cos_bloc, label="bloc (moteurs actifs)")
    ax.plot(t, cos_egal, ls="--", label="repartition egale 4 moteurs")
    ax.set_ylabel("cos phi moyen")
    ax.set_xlabel("temps [s]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

fig.suptitle("Allocation de couple : max cos phi + choix automatique des moteurs actifs   (v_m = 10 km/h)")
fig.tight_layout()
sortie = pathlib.Path(__file__).parent / "allocation_scenarios.png"
fig.savefig(sortie, dpi=110)
print("Figure enregistree :", sortie)
plt.show()
