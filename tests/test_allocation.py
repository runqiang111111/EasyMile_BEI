"""Tests du bloc allocation sur les 4 situations convenues avec l'equipe.

Les entrees sont generiques (en attendant les blocs des autres) mais raisonnables :
    v_m   = 10 km/h                 (v_max = 15 km/h)
    tau_G = 200 N.m cote roue       (~ resistance au roulement : R_w * c_rr * m * g = 0.24*0.01*7636*9.81 ~ 180 N.m)
    M_G   = 300 N.m                 (ordre de grandeur d'un moment de lacet demande)
    delta = 10 deg                  (braquage moyen)
"""
import numpy as np
import pytest
from ezdolly.params import VehicleParams
from ezdolly.allocation import (allocation, angles_roues, vitesses_moteurs, matrice_B,
                                couple_max_roues, cos_phi_roues, repartition_egale)

p = VehicleParams()
V_M = 10 / 3.6
TAU_G = 200.0
M_G = 300.0
DELTA = np.deg2rad(10)

# 4 moteurs differents (une feuille Excel par roue, ordre FL, FR, RL, RR)
EFF_DIFF = ("Efficiency Orig", "Efficiency randomly modified", "Efficiency frozen modification", "Efficiency Orig")
CAR_DIFF = ("Carac Orig", "Carac randomly modified", "Carac frozen modification", "Carac Orig")


def verifier(tau_ij, M_G_star, tau_G, v_m, delta_G_star, feuilles_carac=("Carac Orig",) * 4):
    """Les 2 contraintes du probleme doivent etre respectees :
    1. B tau = V : on obtient exactement tau_G et M_G demandes
    2. -T_max <= tau_ij <= T_max : aucun moteur ne depasse son couple max"""
    B = matrice_B(angles_roues(delta_G_star, p), p)
    np.testing.assert_allclose(B @ tau_ij, [tau_G, M_G_star], atol=1e-3)
    T_max = couple_max_roues(vitesses_moteurs(v_m, delta_G_star, p), feuilles_carac)
    assert np.all(np.abs(tau_ij) <= T_max + 1e-6)


# ------------------------------------------------------------ 1. tout droit
def test_tout_droit():
    tau_ij = allocation(0.0, TAU_G, V_M, 0.0)
    verifier(tau_ij, 0.0, TAU_G, V_M, 0.0)
    # 4 moteurs identiques, pas de braquage ni de moment : les 4 roues font le meme effort tau_G / (4 r eta)
    np.testing.assert_allclose(tau_ij, TAU_G / (4 * p.r * p.eta), atol=1e-4)


# ------------------------------------------------------------ 2. virage a gauche (delta_G > 0 constant)
def test_virage_gauche():
    tau_ij = allocation(M_G, TAU_G, V_M, DELTA)
    verifier(tau_ij, M_G, TAU_G, V_M, DELTA)
    # plus on demande de moment vers la gauche, plus les roues droites poussent par rapport aux gauches
    plus = allocation(2 * M_G, TAU_G, V_M, DELTA)
    assert (plus[1] - plus[0]) > (tau_ij[1] - tau_ij[0])     # FR - FL augmente


# ------------------------------------------------------------ 3. virage a droite (delta_G < 0 constant)
def test_virage_droite():
    tau_ij = allocation(-M_G, TAU_G, V_M, -DELTA)
    verifier(tau_ij, -M_G, TAU_G, V_M, -DELTA)
    # moteurs identiques : c'est le miroir du virage a gauche (FL<->FR, RL<->RR)
    gauche = allocation(M_G, TAU_G, V_M, DELTA)
    np.testing.assert_allclose(tau_ij, gauche[[1, 0, 3, 2]], atol=1e-4)


# ------------------------------------------------------------ 4. trajet quelconque
def trajet():
    """Tout droit -> entree progressive dans un virage a gauche -> virage tenu -> sortie -> tout droit.
    Braquage et moment varient lentement (rampes), pas de sinusoide."""
    t = np.arange(0, 12, 0.1)
    delta = np.deg2rad(np.interp(t, [0, 2, 4, 7, 9, 12], [0, 0, 12, 12, 0, 0]))
    M = M_G * delta / DELTA            # moment demande proportionnel au braquage
    return t, delta, M


def test_trajet_quelconque():
    t, delta, M = trajet()
    for d, m in zip(delta, M):
        tau_ij = allocation(m, TAU_G, V_M, d, feuilles_efficiency=EFF_DIFF, feuilles_carac=CAR_DIFF)
        verifier(tau_ij, m, TAU_G, V_M, d, CAR_DIFF)


# ------------------------------------------------------------ l'optimisation sert-elle a quelque chose ?
@pytest.mark.parametrize("M, delta_deg", [(0.0, 0.0), (M_G, 10.0), (-M_G, -10.0)])
def test_meilleur_que_repartition_egale(M, delta_deg):
    """Avec des moteurs differents, la somme des cos phi doit etre >= celle de la repartition egale."""
    d = np.deg2rad(delta_deg)
    omega = vitesses_moteurs(V_M, d, p)
    tau_opt = allocation(M, TAU_G, V_M, d, feuilles_efficiency=EFF_DIFF, feuilles_carac=CAR_DIFF)
    tau_egal = repartition_egale(matrice_B(angles_roues(d, p), p), np.array([TAU_G, M]))
    assert cos_phi_roues(tau_opt, omega, EFF_DIFF).sum() >= cos_phi_roues(tau_egal, omega, EFF_DIFF).sum() - 1e-9


# ------------------------------------------------------------ demande impossible
def test_demande_impossible():
    """Si on demande plus que ce que les moteurs peuvent donner : avertissement, et les bornes restent respectees."""
    with pytest.warns(UserWarning):
        tau_ij = allocation(0.0, 10_000.0, V_M, 0.0)          # > 4 r T_max ~ 4000 N.m
    T_max = couple_max_roues(vitesses_moteurs(V_M, 0.0, p))
    assert np.all(np.abs(tau_ij) <= T_max + 1e-6)
