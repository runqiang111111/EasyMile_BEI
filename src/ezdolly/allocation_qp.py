"""Bloc 3 (version 2) : allocation de couple par minimisation quadratique (QP).

Cette version NE REMPLACE PAS allocation.py : c'est une deuxieme methode, avec les memes entrees/sortie.
Explications detaillees : docs/allocation_qp.pdf

Entrees :
    M_G_star     moment de lacet demande                                   [N.m]
    tau_G        couple d'avance total demande, cote roue                  [N.m]
    v_m          vitesse du vehicule mesuree                               [m/s]
    delta_G_star angle de braquage de la roue virtuelle (positif a gauche) [rad]
Sortie :
    tau_ij       couples MOTEUR [tau_FL, tau_FR, tau_RL, tau_RR]           [N.m]

Probleme resolu a chaque pas de temps :
    variables : tau+ >= 0, tau- >= 0 (tau = tau+ - tau-), S (ecart sur la demande)

    min J = 1/2 (tau - tau*)^T W (tau - tau*)          1. rester pres du pic de cos phi
          + c^T (tau+ + tau-)                          2. penalisation L1 : prefere un mode (traction...)
          + S^T Q S                                    3. ecart si les moteurs saturent
          + 1/2 (tau - tau_prec)^T R (tau - tau_prec)  4. pas de saut de couple (lissage)

    s.c.  B tau + S = V                    (V = [tau_G, M_G_star])
          0 <= tau+ <= T_max,  0 <= tau- <= T_max
          |tau - tau_prec| <= dtau_max * dt  (pente de couple limitee, contrainte dure)

Utilisation (le bloc a une memoire : le couple du pas precedent) :
    from ezdolly.allocation_qp import AllocationQP
    bloc = AllocationQP(dt=0.01)
    a chaque pas :  tau_ij = bloc(M_G_star, tau_G, v_m, delta_G_star)
"""
import numpy as np
from scipy.optimize import minimize

try:                                   # import dans le package (src/...)
    from .params import VehicleParams
    from .double_ackermann import wheel_angles
    from .allocation import (vitesses_moteurs, modele_cos_phi, couple_max_roues, matrice_B,
                             FEUILLES_EFFICIENCY, FEUILLES_CARAC)
except ImportError:                    # import en script, fichiers dans le meme dossier
    from params import VehicleParams
    from double_ackermann import wheel_angles
    from allocation import (vitesses_moteurs, modele_cos_phi, couple_max_roues, matrice_B,
                            FEUILLES_EFFICIENCY, FEUILLES_CARAC)


# =====================================================================================
# 1. n = 1 - cos phi  sous forme canonique
# =====================================================================================
def coefficients_beta(feuille):
    """cos phi = beta0 + beta1 tau + beta2 w + beta3 tau^2 + beta4 w tau + beta5 w^2   (w en tr/min).
    Renvoie (beta0, ..., beta5) a partir du modele ajuste dans allocation.py."""
    a1, a2, a3, a4, a5, a6 = modele_cos_phi(feuille)       # ordre de allocation.py : tau^2, w^2, tau w, tau, w, 1
    return a6, a4, a5, a1, a3, a2


def forme_canonique(omega, feuille):
    """Avec w connu, n = 1 - cos phi est un polynome de degre 2 en tau :
        n(tau) = -beta3 (tau + alpha1)^2 - alpha0
    Renvoie (W_i, tau_star, n_min) :
        W_i      = -beta3                   (> 0 car beta3 < 0 : la parabole de cos phi est tournee vers le bas)
        tau_star = -alpha1                  couple du pic de cos phi a cette vitesse
        n_min    = 1 - cos phi max          valeur de n au pic (= -alpha0)"""
    b0, b1, b2, b3, b4, b5 = coefficients_beta(feuille)
    alpha1 = (b1 + b4 * omega) / (2 * b3)
    c0 = b0 + b2 * omega + b5 * omega**2                     # partie de cos phi qui ne depend pas de tau
    alpha0 = -(1 - c0) - b3 * alpha1**2                      # pour que n(tau) = 1 - cos phi exactement
    return -b3, -alpha1, -alpha0


# =====================================================================================
# 2. le probleme QP
# =====================================================================================
def resoudre_qp(B, V, W, tau_star, c, Q, R, tau_prec, borne_bas, borne_haut):
    """Resout le QP. Variables x = [tau+ (4), tau- (4), S (2)].
    Renvoie (tau_ij, S)."""
    I = np.eye(4)
    P = np.hstack([I, -I, np.zeros((4, 2))])      # tau = P x = tau+ - tau-
    Ps = np.hstack([np.zeros((2, 8)), np.eye(2)])  # S   = Ps x
    c_x = np.concatenate([c, c, np.zeros(2)])       # c^T (tau+ + tau-)

    def J(x):
        tau, S = P @ x, Ps @ x
        e, d = tau - tau_star, tau - tau_prec
        return 0.5 * e @ (W * e) + c_x @ x + S @ Q @ S + 0.5 * d @ (R * d)

    def grad_J(x):
        tau, S = P @ x, Ps @ x
        return P.T @ (W * (tau - tau_star) + R * (tau - tau_prec)) + c_x + Ps.T @ (2 * Q @ S)

    T_max = np.maximum(np.abs(borne_bas), np.abs(borne_haut))
    contraintes = [
        {"type": "eq",   "fun": lambda x: B @ (P @ x) + Ps @ x - V,   "jac": lambda x: B @ P + Ps},  # B tau + S = V
        {"type": "ineq", "fun": lambda x: P @ x - borne_bas,          "jac": lambda x: P},           # tau >= bas
        {"type": "ineq", "fun": lambda x: borne_haut - P @ x,         "jac": lambda x: -P},          # tau <= haut
    ]
    # point de depart : tau_prec ramene dans les bornes
    tau_0 = np.clip(tau_prec, borne_bas, borne_haut)
    x0 = np.concatenate([np.maximum(tau_0, 0), np.maximum(-tau_0, 0), V - B @ tau_0])
    resultat = minimize(J, x0, jac=grad_J, method="SLSQP",
                        bounds=[(0, t) for t in T_max] * 2 + [(None, None)] * 2,
                        constraints=contraintes, options={"ftol": 1e-12, "maxiter": 500})
    x = resultat.x
    tau_ij = P @ x
    tau_ij[np.abs(tau_ij) < 1e-6] = 0.0            # la L1 donne des zeros exacts, on nettoie l'arrondi numerique
    return tau_ij, Ps @ x


# =====================================================================================
# 3. le bloc
# =====================================================================================
class AllocationQP:
    """Bloc d'allocation QP avec memoire (couple du pas precedent, pour limiter les sauts).

    Parametres de reglage :
        c_ij        poids L1 par moteur [FL, FR, RL, RR]. Plus petit = moteur prefere.
                    (0.3 avant, 0.7 arriere -> on prefere la traction)
        poids_L1    facteur d'echelle devant c (voir docs/allocation_qp.pdf : W ~ 1e-4, il faut un c du meme ordre)
        q_tau, q_M  poids de l'ecart S sur tau_G et sur M_G : Q = diag(q_tau, q_M). Grand = on colle a la demande.
        r_lissage   poids du terme 1/2 (tau - tau_prec)^T R (tau - tau_prec), R = r_lissage * I
        dtau_max    pente max du couple moteur [N.m/s] (contrainte dure)
        dt          pas de temps entre deux appels [s]
    """

    def __init__(self, p=None, dt=0.01, c_ij=(0.3, 0.3, 0.7, 0.7), poids_L1=5e-3,
                 q_tau=10.0, q_M=10.0, r_lissage=1e-4, dtau_max=100.0,
                 feuilles_efficiency=FEUILLES_EFFICIENCY, feuilles_carac=FEUILLES_CARAC):
        self.p = p or VehicleParams()
        self.dt = dt
        self.c = poids_L1 * np.array(c_ij, float)
        self.Q = np.diag([q_tau, q_M])
        self.R = r_lissage * np.ones(4)
        self.dtau_max = dtau_max
        self.feuilles_efficiency = feuilles_efficiency
        self.feuilles_carac = feuilles_carac
        self.tau_prec = None                 # pas de memoire au premier appel
        self.dernier = {}                    # details du dernier calcul (pour les tests et l'affichage)

    def reinitialiser(self):
        self.tau_prec = None

    def __call__(self, M_G_star, tau_G, v_m, delta_G_star):
        p = self.p
        delta_ij = np.array(wheel_angles(delta_G_star, p))
        omega_ij = vitesses_moteurs(v_m, delta_G_star, p)
        B = matrice_B(delta_ij, p)
        V = np.array([tau_G, M_G_star])
        T_max = couple_max_roues(omega_ij, self.feuilles_carac)

        # forme canonique de n = 1 - cos phi pour chaque moteur
        canon = [forme_canonique(w, f) for w, f in zip(omega_ij, self.feuilles_efficiency)]
        W = np.array([k[0] for k in canon])
        tau_star = np.array([k[1] for k in canon])

        # 3e contrainte : pas de saut de couple entre deux appels
        if self.tau_prec is None:            # premier appel : seulement les bornes T_max
            tau_prec, R = np.zeros(4), np.zeros(4)
            bas, haut = -T_max, T_max
        else:
            tau_prec, R = self.tau_prec, self.R
            pas = self.dtau_max * self.dt
            bas = np.maximum(-T_max, tau_prec - pas)
            haut = np.minimum(T_max, tau_prec + pas)

        tau_ij, S = resoudre_qp(B, V, W, tau_star, self.c, self.Q, R, tau_prec, bas, haut)
        self.tau_prec = tau_ij.copy()
        self.dernier = dict(omega_ij=omega_ij, T_max=T_max, tau_star=tau_star, W=W, S=S,
                            borne_bas=bas, borne_haut=haut)
        return tau_ij


def allocation_qp(M_G_star, tau_G, v_m, delta_G_star, **reglages):
    """Version sans memoire (un seul appel, pas de limite de pente) : pratique pour tester un point."""
    return AllocationQP(**reglages)(M_G_star, tau_G, v_m, delta_G_star)
