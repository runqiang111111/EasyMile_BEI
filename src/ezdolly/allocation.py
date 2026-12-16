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

Moteurs en standby (couple 0) : quand les moteurs travaillent loin de leur zone de cos phi optimal
(faible couple), il vaut mieux en arreter certains. Le bloc compare automatiquement a chaque appel :
traction (avant seuls), propulsion (arriere seuls) et 4 moteurs ; et un couple optimise proche de 0
est mis a 0 exactement (voir allocation_avec_mode).
"""
import warnings
from functools import lru_cache

import numpy as np
import openpyxl
from scipy.optimize import minimize, lsq_linear

try:                                   # import dans le package (src/...)
    from .params import VehicleParams, DATA_XLSX
    from .double_ackermann import wheel_angles, wheel_speeds
except ImportError:                    # import en script, fichiers dans le meme dossier
    from params import VehicleParams, DATA_XLSX
    from double_ackermann import wheel_angles, wheel_speeds


# =====================================================================================
# 1. GEOMETRIE (a partir du bloc double Ackermann)
# =====================================================================================
def vitesses_moteurs(v_m, delta_G_star, p):
    """Vitesse de rotation de chaque moteur [tr/min], a partir des vitesses au sol v_ij du double Ackermann.
    vitesse roue = v_ij / R_w [rad/s], vitesse moteur = r * vitesse roue, puis conversion en tr/min."""
    v_ij = np.array(wheel_speeds(v_m, delta_G_star, p))     # vitesse au sol de chaque roue [m/s]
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


# Modes candidats : nom -> moteurs actifs (indices dans [FL, FR, RL, RR]). Les autres sont en standby (couple 0).
MODES = {
    "traction":   (0, 1),          # seuls les moteurs AVANT tournent
    "propulsion": (2, 3),          # seuls les moteurs ARRIERE tournent
    "4 moteurs":  (0, 1, 2, 3),
}
NOMS_ROUES = ("FL", "FR", "RL", "RR")
SEUIL_ZERO = 0.5                   # [N.m] un couple optimise plus petit que ca est mis a 0 (moteur en standby)


def optimiser(B, V, omega_ij, T_max, feuilles_efficiency, actifs=(0, 1, 2, 3)):
    """max somme cos phi des moteurs ACTIFS  s.c.  B tau = V  et  -T_max <= tau <= T_max.
    Les moteurs non actifs ont un couple 0 (standby). Renvoie (tau_ij, faisable)."""
    actifs = list(actifs)
    B_a, T_a = B[:, actifs], T_max[actifs]
    tau_ij = np.zeros(4)

    if len(actifs) == 2:
        # 2 inconnues pour 2 equations : une seule solution, rien a optimiser
        try:
            tau_ij[actifs] = np.linalg.solve(B_a, V)
        except np.linalg.LinAlgError:
            return tau_ij, False
    else:
        f_a = [feuilles_efficiency[i] for i in actifs]
        resultat = minimize(                                   # scipy MINIMISE : on minimise -(somme cos phi)
            fun=lambda tau: -np.sum([cos_phi(t, omega_ij[i], f) for t, i, f in zip(tau, actifs, f_a)]),
            x0=np.clip(repartition_egale(B_a, V), -T_a, T_a),  # point de depart : repartition egale
            method="SLSQP",
            bounds=[(-t, t) for t in T_a],
            constraints={"type": "eq", "fun": lambda tau: B_a @ tau - V},
            options={"ftol": 1e-10, "maxiter": 200},
        )
        if not resultat.success:
            return tau_ij, False
        tau_ij[actifs] = resultat.x

    faisable = bool(np.abs(B @ tau_ij - V).max() <= 1e-3 and np.all(np.abs(tau_ij) <= T_max + 1e-9))
    return tau_ij, faisable


def nom_du_mode(actifs):
    for nom, a in MODES.items():
        if tuple(actifs) == a:
            return nom
    return f"{len(actifs)} moteurs (" + ", ".join(NOMS_ROUES[i] for i in actifs) + ")"


def cos_phi_moyen_actifs(tau_ij, omega_ij, feuilles_efficiency):
    """cos phi moyen des moteurs qui tournent (un moteur en standby ne compte pas)."""
    actifs = tau_ij != 0
    if not actifs.any():
        return 0.0
    return cos_phi_roues(tau_ij, omega_ij, feuilles_efficiency)[actifs].mean()


def allocation_avec_mode(M_G_star, tau_G, v_m, delta_G_star, p=None,
                         feuilles_efficiency=FEUILLES_EFFICIENCY, feuilles_carac=FEUILLES_CARAC,
                         traction_autorisee=True):
    """Comme allocation(), mais renvoie aussi le mode choisi : (tau_ij, mode).
    mode = "traction", "propulsion", "4 moteurs" ou par ex. "3 moteurs (FL, FR, RL)".

    Choix du mode (comparaison automatique) :
        1. on resout le probleme pour chaque mode (traction, propulsion, 4 moteurs) ;
        2. si un couple optimise est presque nul (|tau| < SEUIL_ZERO), on met ce moteur en standby (tau = 0)
           et on re-optimise avec les moteurs restants ;
        3. parmi les solutions qui respectent les contraintes, on garde celle dont les moteurs ACTIFS
           ont le meilleur cos phi MOYEN.
    A faible couple, 2 moteurs gagnent : chacun recoit le double de couple et se rapproche de son pic de cos phi.
    A fort couple, les 4 moteurs gagnent (ou bien 2 moteurs seuls depasseraient T_max).
    traction_autorisee=False : on n'utilise que le mode 4 moteurs.
    """
    p = p or VehicleParams()
    delta_ij = np.array(wheel_angles(delta_G_star, p))      # bloc double Ackermann
    omega_ij = vitesses_moteurs(v_m, delta_G_star, p)
    B = matrice_B(delta_ij, p)
    V = np.array([tau_G, M_G_star])
    T_max = couple_max_roues(omega_ij, feuilles_carac)

    modes = MODES if traction_autorisee else {"4 moteurs": MODES["4 moteurs"]}
    candidats = []                                           # liste de (tau_ij, mode)
    for actifs in modes.values():
        tau_ij, ok = optimiser(B, V, omega_ij, T_max, feuilles_efficiency, actifs)
        if not ok:
            continue
        # couples presque nuls -> standby, puis on re-optimise avec les moteurs restants
        restants = tuple(i for i in actifs if abs(tau_ij[i]) >= SEUIL_ZERO)
        if traction_autorisee and len(restants) >= 2 and restants != tuple(actifs):
            tau_reduit, ok_reduit = optimiser(B, V, omega_ij, T_max, feuilles_efficiency, restants)
            if ok_reduit:
                tau_ij, actifs = tau_reduit, restants
        candidats.append((tau_ij, nom_du_mode(actifs)))

    if candidats:
        return max(candidats, key=lambda c: cos_phi_moyen_actifs(c[0], omega_ij, feuilles_efficiency))

    # aucun mode ne peut satisfaire la demande (trop de couple ou de moment pour les moteurs) :
    # on renvoie ce qui s'en approche le plus en respectant les bornes
    warnings.warn(f"Demande infaisable (tau_G={tau_G:.0f}, M_G={M_G_star:.0f}) : on s'en approche au mieux")
    return lsq_linear(B, V, bounds=(-T_max, T_max)).x, "4 moteurs"


def allocation(M_G_star, tau_G, v_m, delta_G_star, p=None,
               feuilles_efficiency=FEUILLES_EFFICIENCY, feuilles_carac=FEUILLES_CARAC,
               traction_autorisee=True):
    """Point d'entree du bloc : renvoie tau_ij, les 4 couples moteur [N.m]
    (un moteur en standby a un couple 0, par ex. tau_RL = tau_RR = 0 en mode traction)."""
    tau_ij, _ = allocation_avec_mode(M_G_star, tau_G, v_m, delta_G_star, p,
                                     feuilles_efficiency, feuilles_carac, traction_autorisee)
    return tau_ij
