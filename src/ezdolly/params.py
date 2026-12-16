"""Parametres du vehicule (fiche vehicule du BEI) et conventions.

Conventions : x vers l'avant, y vers la gauche, psi_dot > 0 a gauche.
Ordre des roues partout : [FL, FR, RL, RR] = [avant-gauche, avant-droite, arriere-gauche, arriere-droite].
Notation : r = rapport de reduction (26), R_w = rayon de roue (0.24 m), rho = rayon de virage.

Notation Variables : 

    v_m       = vitesse du vehicule mesurée [m/s]
    delta_G_star = angle de braquage de la direction [rad] (positif a gauche)
    psi_dot_m = vitesse de lacet [rad/s] (positif a gauche)
    tau_G    = couple d'avance total [N.m] (positif a gauche)
    M_G_star     = moment de lacet [N.m] (positif a gauche)
    R       = rayon de virage [m]
    delta_ij = table des angles de braquage de chaque roue [rad] (positif a gauche)
    tau_ij = table des couples de chaque roue [N.m] (positif a gauche)

"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DATA_XLSX = Path(__file__).resolve().parents[2] / "data" / "Donnees_BEI_2025.xlsx"
WHEELS = ("FL", "FR", "RL", "RR")


# =====================================================================================
# 1. VEHICULE
# =====================================================================================
@dataclass
class VehicleParams:
    # --- geometrie ---
    L: float = 4.8            # empattement [m] : distance essieu avant - essieu arriere
    w: float = 2.2            # voie [m] : distance roue gauche - roue droite sur un meme essieu
    R_w: float = 0.24         # rayon de roue [m] : convertit couple roue <-> force au sol (F = tau / R_w)
    # --- transmission ---
    r: float = 26.0           # rapport de reduction moteur -> roue (couple roue = r * eta * couple moteur)
    eta: float = 1.0          # rendement de la transmission [-] (1 = sans pertes, hypothese faute de donnee)
    tau_nom: float = 34.3     # couple nominal d'UN moteur [N.m] (un moteur par roue, 4 au total)
    theta: float = 0.05       # retard equivalent de la chaine de couple [s] (suppose : commande -> couple au sol)
    # --- masse ---
    m_empty: float = 4900.0   # masse a vide [kg]
    m_full: float = 11900.0   # masse en charge maximale [kg] (vide + charge max 7 t)
    # --- conditions d'usage ---
    v_max: float = 15 / 3.6   # vitesse maximale [m/s] (15 km/h)
    c_rr: float = 0.01        # coefficient de resistance au roulement [-] (hypothese, valeur typique pneu/route)
    g: float = 9.81           # acceleration de la pesanteur [m/s^2]

    @property
    def xs(self):
        """Abscisses des roues [m] (FL, FR, RL, RR), origine au centre du vehicule."""
        return np.array([self.L / 2, self.L / 2, -self.L / 2, -self.L / 2])

    @property
    def ys(self):
        """Ordonnees des roues [m] (FL, FR, RL, RR), y > 0 a gauche."""
        return np.array([self.w / 2, -self.w / 2, self.w / 2, -self.w / 2])

    def Iz(self, m):
        """Inertie de lacet [kg.m^2] : boite uniforme 6.4 x 3.0 m (=> Iz ~ 4.16 m)
        (pourquoi une boite : pas de donnee d'inertie dans la fiche, on suppose la masse repartie
         uniformement sur l'encombrement du vehicule)."""
        return m * (6.4**2 + 3.0**2) / 12.0

    @property
    def m_design(self):
        """Masse de conception [kg] = moyenne geometrique de m_empty et m_full (~ 7636 kg)
        (pourquoi geometrique : l'ecart relatif de gain est le meme a vide et en charge, ~ x1.56)."""
        return float(np.sqrt(self.m_empty * self.m_full))

    @property
    def tau_wheels_max(self):
        """Couple total disponible aux 4 roues [N.m] = 4 r eta tau_nom (~ 3567 N.m)."""
        return 4 * self.r * self.eta * self.tau_nom


# =====================================================================================
# 2. YAW CONTROLLER (PI de vitesse de lacet)
# =====================================================================================
@dataclass
class YawControlParams:
    Tc: float = 0.2                       # constante de temps de boucle fermee visee [s] (regle SIMC :
                                          #   plus petit = plus rapide mais plus de couple demande)
    Ts: float = 0.005                     # periode d'echantillonnage du controleur [s] (pas de l'integrateur)
    mass_design: Optional[float] = None   # masse utilisee pour regler les gains [kg]
                                          #   (None => VehicleParams.m_design, car la masse reelle est inconnue)
    Kp: Optional[float] = None            # gain proportionnel impose [N.m.s/rad] (None => calcule par SIMC)
    Ki: Optional[float] = None            # gain integral impose [N.m/rad] (None => calcule par SIMC)
    saturate: bool = True                 # activer la saturation +-M_max (et donc l'anti-windup)