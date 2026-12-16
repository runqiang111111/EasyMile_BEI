"""Bloc 3 : allocation de couple.

Entrees :
    M_G_star     moment de lacet demande (sortie du yaw controller)       [N.m]
    tau_G        couple d'avance total demande, cote roue                  [N.m]
    v_m          vitesse du vehicule mesuree                               [m/s]
    delta_G_star angle de braquage de la roue virtuelle (positif a gauche) [rad]
Sortie :
    tau_ij       couples MOTEUR [tau_FL, tau_FR, tau_RL, tau_RR]           [N.m]

Probleme d'optimisation :
    max   somme_ij cos_phi_ij(tau_ij)             (les 4 moteurs travaillent avec le meilleur cos phi)
    s.c.  B tau = V,   V = [tau_G, M_G_star]      (on obtient exactement l'avance et le lacet demandes)
          -T_max(omega_ij) <= tau_ij <= T_max(omega_ij)   (couple max du moteur, depend de sa vitesse)

Utilisation (par les autres blocs) :
    from ezdolly.allocation import allocation
    tau_ij = allocation(M_G_star, tau_G, v_m, delta_G_star)

Moteurs : chaque roue a son propre moteur, decrit par une feuille Excel "Efficiency ..." (cos phi)
et une feuille "Carac ..." (couple max). Si les 4 moteurs sont identiques, l'optimum est la repartition
egale (symetrie avant/arriere) ; l'optimisation devient utile quand les moteurs sont differents.
"""
import warnings
from functools import lru_cache

import numpy as np
import openpyxl
from scipy.optimize import minimize, lsq_linear

try:                                   # import dans le package (src/...)
    from .params import VehicleParams, DATA_XLSX
except ImportError:                    # import en script, fichiers dans le meme dossier
    from params import VehicleParams, DATA_XLSX


# =====================================================================================
# 1. GEOMETRIE (TEMPORAIRE : en attendant le bloc double Ackermann d'un coequipier)
# =====================================================================================
def angles_roues(delta_G_star, p):
    """Angles de braquage des 4 roues [FL, FR, RL, RR] [rad] (double Ackermann)."""
    t = np.tan(delta_G_star)
    q = p.w / p.L
    d_fl = np.arctan(t / (1 - q * t))
    d_fr = np.arctan(t / (1 + q * t))
    return np.array([d_fl, d_fr, -d_fl, -d_fr])   # les roues arriere braquent a l'oppose


def vitesses_moteurs(v_m, delta_G_star, p):
    """Vitesse de rotation de chaque moteur [tr/min].
    En virage, chaque roue parcourt un cercle different : v_ij = v_m * (distance roue-centre du virage) / rho.
    Puis : vitesse roue = v_ij / R_w [rad/s], vitesse moteur = r * vitesse roue, conversion en tr/min."""
    k = 2 * np.tan(delta_G_star) / p.L                      # courbure 1/rho
    v_ij = v_m * np.hypot(p.xs * k, 1 - p.ys * k)           # vitesse au sol de chaque roue [m/s]
    return v_ij / p.R_w * p.r * 60 / (2 * np.pi)


# =====================================================================================
# 2. MODELE MOTEUR (a partir du fichier Excel)
# =====================================================================================
# une feuille par roue, dans l'ordre [FL, FR, RL, RR]
FEUILLES_EFFICIENCY = ("Efficiency Orig",) * 4
FEUILLES_CARAC = ("Carac Orig",) * 4


@lru_cache(maxsize=None)               # le fichier n'est lu qu'une seule fois, meme si on appelle 1000 fois
def modele_cos_phi(feuille="Efficiency Orig"):
    """Ajuste cos phi(omega, tau) = a1 tau^2 + a2 omega^2 + a3 tau omega + a4 tau + a5 omega + a6
    sur les mesures (moindres carres). Renvoie les 6 coefficients (a1..a6)."""
    ws = openpyxl.load_workbook(DATA_XLSX, data_only=True)[feuille]
    # colonnes : vitesse [rpm], couple [N.m], cos phi, cat, size. La ligne "size = 100" est factice (graphique).
    mesures = np.array([r[:3] for r in ws.iter_rows(min_row=3, values_only=True)
                        if r[0] and r[2] and r[4] == 1.0], float)
    w, T, c = mesures.T
    x, y = w / 1000, T / 50            # on normalise pour que le calcul soit precis
    Phi = np.column_stack([y**2, x**2, x * y, y, x, np.ones_like(x)])
    k = np.linalg.lstsq(Phi, c, rcond=None)[0]
    return np.array([k[0] / 50**2, k[1] / 1e6, k[2] / (50 * 1e3), k[3] / 50, k[4] / 1e3, k[5]])


def cos_phi(tau, omega, feuille="Efficiency Orig"):
    """cos phi d'un moteur au couple tau [N.m] et a la vitesse omega [tr/min] (marche aussi avec des tableaux)."""
    a1, a2, a3, a4, a5, a6 = modele_cos_phi(feuille)
    return a1 * tau**2 + a2 * omega**2 + a3 * tau * omega + a4 * tau + a5 * omega + a6


@lru_cache(maxsize=None)
def _table_couple_max(feuille="Carac Orig", colonne=6):
    ws = openpyxl.load_workbook(DATA_XLSX, data_only=True)[feuille]
    lignes = [r[:7] for r in ws.iter_rows(min_row=2, values_only=True)
              if all(isinstance(v, (int, float)) for v in r[:7])]
    table = np.array(lignes, float)
    return table[:, 0], table[:, colonne]


def couple_max(omega, feuille="Carac Orig", colonne=6):
    """T_max(omega) [N.m] lu dans la courbe constructeur, interpole entre les points.
    colonne : 2 = couple 5 min, 4 = couple 30 min, 6 = couple 60 min (fonctionnement continu, par defaut)."""
    rpm, Tmax = _table_couple_max(feuille, colonne)
    return np.interp(omega, rpm, Tmax)


def cos_phi_roues(tau_ij, omega_ij, feuilles=FEUILLES_EFFICIENCY):
    """cos phi des 4 moteurs, chacun avec son propre modele."""
    return np.array([cos_phi(t, w, f) for t, w, f in zip(tau_ij, omega_ij, feuilles)])


def couple_max_roues(omega_ij, feuilles=FEUILLES_CARAC):
    """T_max des 4 moteurs, chacun avec sa propre courbe."""
    return np.array([couple_max(w, f) for w, f in zip(omega_ij, feuilles)])


# =====================================================================================
# 3. CONTRAINTE B tau = V
# =====================================================================================
def matrice_B(delta_ij, p):
    """Matrice B (2 x 4) telle que  B @ tau_ij = [tau_G, M_G].

    Distances (centre G au milieu du vehicule) :
        a = distance G -> essieu avant  = L/2
        c = distance G -> essieu arriere = L/2
        b = demi-voie                    = w/2
    Force au sol d'une roue : F_ij = r * eta * tau_ij / R_w   (couple moteur -> couple roue -> force)

    Ligne 1 (avance) : tau_G = somme  r * eta * tau_ij * cos(delta_ij)        (couple cote roue)
    Ligne 2 (lacet)  : M_z   = F_FL (a sin d_FL - b cos d_FL) + F_FR ( a sin d_FR + b cos d_FR)
                             + F_RL (-c sin d_RL - b cos d_RL) + F_RR (-c sin d_RR + b cos d_RR)
    """
    a, c, b = p.L / 2, p.L / 2, p.w / 2
    d_fl, d_fr, d_rl, d_rr = delta_ij
    k = p.r * p.eta / p.R_w                                   # force [N] par N.m de couple moteur
    ligne_avance = p.r * p.eta * np.cos(delta_ij)
    ligne_lacet = k * np.array([
        a * np.sin(d_fl) - b * np.cos(d_fl),
        a * np.sin(d_fr) + b * np.cos(d_fr),
        -c * np.sin(d_rl) - b * np.cos(d_rl),
        -c * np.sin(d_rr) + b * np.cos(d_rr),
    ])
    return np.vstack([ligne_avance, ligne_lacet])


# =====================================================================================
# 4. LE BLOC
# =====================================================================================
def repartition_egale(B, V):
    """Solution de reference (etape 1) : min somme tau^2 s.c. B tau = V  ->  tau = B^T (B B^T)^-1 V."""
    return B.T @ np.linalg.solve(B @ B.T, V)


def allocation(M_G_star, tau_G, v_m, delta_G_star, p=None,
               feuilles_efficiency=FEUILLES_EFFICIENCY, feuilles_carac=FEUILLES_CARAC):
    """Point d'entree du bloc : renvoie tau_ij, les 4 couples moteur [N.m] qui maximisent la somme des cos phi."""
    p = p or VehicleParams()
    delta_ij = angles_roues(delta_G_star, p)
    omega_ij = vitesses_moteurs(v_m, delta_G_star, p)
    B = matrice_B(delta_ij, p)
    V = np.array([tau_G, M_G_star])
    T_max = couple_max_roues(omega_ij, feuilles_carac)
    bornes = [(-t, t) for t in T_max]                         # -T_max <= tau_ij <= T_max

    # point de depart : la repartition egale, ramenee dans les bornes
    tau_0 = np.clip(repartition_egale(B, V), -T_max, T_max)

    # scipy MINIMISE, donc on minimise -(somme des cos phi)
    resultat = minimize(
        fun=lambda tau: -np.sum(cos_phi_roues(tau, omega_ij, feuilles_efficiency)),
        x0=tau_0,
        method="SLSQP",
        bounds=bornes,
        constraints={"type": "eq", "fun": lambda tau: B @ tau - V},
        options={"ftol": 1e-10, "maxiter": 200},
    )
    tau_ij = resultat.x

    # si la demande est impossible (trop de couple ou de moment pour les moteurs),
    # on renvoie ce qui s'en approche le plus en respectant les bornes
    if not resultat.success or np.abs(B @ tau_ij - V).max() > 1e-3:
        warnings.warn(f"Demande infaisable (tau_G={tau_G:.0f}, M_G={M_G_star:.0f}) : on s'en approche au mieux")
        tau_ij = lsq_linear(B, V, bounds=(-T_max, T_max)).x
    return tau_ij
