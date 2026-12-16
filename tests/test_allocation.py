"""Tests du bloc allocation sur les 4 situations convenues avec l'equipe + les moteurs en standby.

Pour VOIR les entrees, les sorties et le cos phi de chaque roue, lancer :
    pytest tests/test_allocation.py -s

Les entrees sont generiques mais raisonnables :
    v_m   = 10 km/h                 (v_max = 15 km/h)
    tau_G = 200 N.m cote roue       (~ resistance au roulement : R_w * c_rr * m * g = 0.24*0.01*7636*9.81 ~ 180 N.m)
    M_G   = 300 N.m                 (ordre de grandeur d'un moment de lacet demande)
    delta = 10 deg                  (braquage moyen)
"""
import numpy as np
import pytest
from ezdolly.params import VehicleParams
from ezdolly.double_ackermann import wheel_angles
from ezdolly.allocation import (allocation, allocation_avec_mode, vitesses_moteurs, matrice_B,
                                couple_max_roues, cos_phi_roues, cos_phi_moyen_actifs, repartition_egale,
                                FEUILLES_EFFICIENCY, FEUILLES_CARAC)

p = VehicleParams()
V_M = 10 / 3.6
TAU_G = 200.0
M_G = 300.0
DELTA = np.deg2rad(10)

# 4 moteurs differents (une feuille Excel par roue, ordre FL, FR, RL, RR)
EFF_DIFF = ("Efficiency Orig", "Efficiency randomly modified", "Efficiency frozen modification", "Efficiency Orig")
CAR_DIFF = ("Carac Orig", "Carac randomly modified", "Carac frozen modification", "Carac Orig")


# =====================================================================================
# Outils : lancer le bloc, afficher le resultat, verifier les contraintes
# =====================================================================================
def lancer(titre, M_G_star, tau_G, v_m, delta_G_star, feuilles_efficiency=FEUILLES_EFFICIENCY,
           feuilles_carac=FEUILLES_CARAC, traction_autorisee=True, afficher=True):
    """Appelle le bloc, affiche entrees / sorties / cos phi de chaque roue, verifie les contraintes.
    Renvoie (tau_ij, mode, cos_ij)."""
    tau_ij, mode = allocation_avec_mode(M_G_star, tau_G, v_m, delta_G_star, None,
                                        feuilles_efficiency, feuilles_carac, traction_autorisee)
    omega_ij = vitesses_moteurs(v_m, delta_G_star, p)
    T_max = couple_max_roues(omega_ij, feuilles_carac)
    cos_ij = cos_phi_roues(tau_ij, omega_ij, feuilles_efficiency)
    B = matrice_B(np.array(wheel_angles(delta_G_star, p)), p)
    tau_G_obtenu, M_obtenu = B @ tau_ij

    if afficher:
        print(f"\n===== {titre} =====")
        print(f"ENTREES : v_m = {v_m * 3.6:.1f} km/h | tau_G = {tau_G:.0f} N.m | "
              f"M_G_star = {M_G_star:.0f} N.m | delta_G_star = {np.rad2deg(delta_G_star):.1f} deg")
        print(f"MODE    : {mode}")
        print(f"  roue | vitesse moteur | T_max  | tau_ij   | cos phi")
        for nom, w, tm, t, c in zip(("FL", "FR", "RL", "RR"), omega_ij, T_max, tau_ij, cos_ij):
            cos_txt = f"{c:.3f}" if t != 0 else "standby"
            print(f"  {nom}   | {w:7.0f} tr/min | {tm:5.1f}  | {t:7.2f}  | {cos_txt}")
        print(f"SORTIES : tau_G obtenu = {tau_G_obtenu:.1f} N.m (demande {tau_G:.0f}) | "
              f"M_z obtenu = {M_obtenu:.1f} N.m (demande {M_G_star:.0f})")
        print(f"          cos phi moyen des moteurs actifs = "
              f"{cos_phi_moyen_actifs(tau_ij, omega_ij, feuilles_efficiency):.3f}")

    # les 2 contraintes du probleme :
    np.testing.assert_allclose([tau_G_obtenu, M_obtenu], [tau_G, M_G_star], atol=1e-3)  # 1. B tau = V
    assert np.all(np.abs(tau_ij) <= T_max + 1e-6)                                       # 2. |tau| <= T_max
    return tau_ij, mode, cos_ij


# =====================================================================================
# 1. tout droit
# =====================================================================================
def test_tout_droit():
    tau_ij, mode, _ = lancer("1. Tout droit", 0.0, TAU_G, V_M, 0.0)
    # faible couple -> 2 moteurs seulement (avant ou arriere), qui se partagent tau_G ; les 2 autres a 0
    assert mode in ("traction", "propulsion")
    assert np.count_nonzero(tau_ij) == 2
    np.testing.assert_allclose(tau_ij[tau_ij != 0], TAU_G / (2 * p.r * p.eta), atol=1e-6)


def test_tout_droit_4_moteurs_impose():
    """Si on interdit le standby : 4 moteurs identiques -> repartition egale tau_G / (4 r eta)."""
    tau_ij, _, _ = lancer("1b. Tout droit, 4 moteurs imposes", 0.0, TAU_G, V_M, 0.0, traction_autorisee=False)
    np.testing.assert_allclose(tau_ij, TAU_G / (4 * p.r * p.eta), atol=1e-4)


# =====================================================================================
# 2. virage a gauche (delta_G > 0 constant)
# =====================================================================================
def test_virage_gauche():
    tau_ij, _, _ = lancer("2. Virage a gauche", M_G, TAU_G, V_M, DELTA)
    plus, _, _ = lancer("2b. Virage a gauche, moment double", 2 * M_G, TAU_G, V_M, DELTA)
    # plus on demande de moment vers la gauche, plus les roues droites poussent par rapport aux gauches
    droite_moins_gauche = lambda t: (t[1] + t[3]) - (t[0] + t[2])
    assert droite_moins_gauche(plus) > droite_moins_gauche(tau_ij)


# =====================================================================================
# 3. virage a droite (delta_G < 0 constant)
# =====================================================================================
def test_virage_droite():
    tau_ij, mode, _ = lancer("3. Virage a droite", -M_G, TAU_G, V_M, -DELTA)
    gauche, mode_g, _ = lancer("", M_G, TAU_G, V_M, DELTA, afficher=False)
    # moteurs identiques : c'est le miroir du virage a gauche (FL<->FR, RL<->RR)
    assert mode == mode_g
    np.testing.assert_allclose(tau_ij, gauche[[1, 0, 3, 2]], atol=1e-4)


# =====================================================================================
# 4. trajet quelconque
# =====================================================================================
def trajet():
    """Tout droit -> entree progressive dans un virage a gauche -> virage tenu -> sortie -> tout droit.
    Braquage et moment varient lentement (rampes), pas de sinusoide."""
    t = np.arange(0, 12, 0.5)
    delta = np.deg2rad(np.interp(t, [0, 2, 4, 7, 9, 12], [0, 0, 12, 12, 0, 0]))
    M = M_G * delta / DELTA            # moment demande proportionnel au braquage
    return t, delta, M


def test_trajet_quelconque():
    print("\n===== 4. Trajet quelconque (4 moteurs differents) =====")
    print("  t [s] | delta [deg] | M_G [N.m] | mode                 | tau FL, FR, RL, RR [N.m]      | cos phi FL, FR, RL, RR")
    t, delta, M = trajet()
    for ti, d, m in zip(t, delta, M):
        tau_ij, mode, cos_ij = lancer("", m, TAU_G, V_M, d, EFF_DIFF, CAR_DIFF, afficher=False)
        taus = " ".join(f"{x:6.2f}" for x in tau_ij)
        coss = " ".join(f"{c:5.3f}" if x != 0 else "  -  " for x, c in zip(tau_ij, cos_ij))
        print(f"  {ti:5.1f} | {np.rad2deg(d):11.1f} | {m:9.0f} | {mode:20s} | {taus} | {coss}")


# =====================================================================================
# Moteurs en standby (couple = 0)
# =====================================================================================
def test_fort_couple_4_moteurs():
    """A fort couple (15 km/h, 1500 N.m), 2 moteurs seuls depasseraient leur T_max -> les 4 travaillent."""
    tau_ij, mode, _ = lancer("5. Fort couple", 0.0, 1500.0, 15 / 3.6, 0.0)
    assert mode == "4 moteurs"
    assert np.all(tau_ij != 0)


@pytest.mark.parametrize("v_kmh, tau_G, M, delta_deg",
                         [(10, 200, 0, 0), (10, 1500, 0, 0), (10, 800, 2000, 10), (15, 1500, 0, 0)])
def test_mode_choisi_est_le_meilleur(v_kmh, tau_G, M, delta_deg):
    """Le mode retenu a un cos phi moyen (moteurs actifs) au moins aussi bon que le mode 4 moteurs impose."""
    v, d = v_kmh / 3.6, np.deg2rad(delta_deg)
    omega = vitesses_moteurs(v, d, p)
    tau_ij, mode, _ = lancer(f"6. Choix du mode ({v_kmh} km/h, tau_G={tau_G}, M={M}, delta={delta_deg})",
                             M, tau_G, v, d)
    tau_4 = allocation(M, tau_G, v, d, traction_autorisee=False)
    assert cos_phi_moyen_actifs(tau_ij, omega, FEUILLES_EFFICIENCY) >= \
        cos_phi_moyen_actifs(tau_4, omega, FEUILLES_EFFICIENCY) - 1e-9


def test_pas_de_couple_presque_nul():
    """Un moteur qui tourne a un couple franc : jamais de 'presque zero' (sinon il est mis a 0 exactement)."""
    _, delta, M = trajet()
    for d, m in zip(delta, M):
        tau_ij = allocation(m, TAU_G, V_M, d, feuilles_efficiency=EFF_DIFF, feuilles_carac=CAR_DIFF)
        assert np.all((tau_ij == 0) | (np.abs(tau_ij) >= 0.5))


# =====================================================================================
# L'optimisation 4 moteurs sert-elle a quelque chose ?
# =====================================================================================
@pytest.mark.parametrize("M, delta_deg", [(0.0, 0.0), (M_G, 10.0), (-M_G, -10.0)])
def test_meilleur_que_repartition_egale(M, delta_deg):
    """4 moteurs imposes, moteurs differents : la somme des cos phi est >= celle de la repartition egale."""
    d = np.deg2rad(delta_deg)
    omega = vitesses_moteurs(V_M, d, p)
    tau_opt, _, cos_opt = lancer(f"7. Optimise vs repartition egale (M={M:.0f}, delta={delta_deg})",
                                 M, TAU_G, V_M, d, EFF_DIFF, CAR_DIFF, traction_autorisee=False)
    tau_egal = repartition_egale(matrice_B(np.array(wheel_angles(d, p)), p), np.array([TAU_G, M]))
    cos_egal = cos_phi_roues(tau_egal, omega, EFF_DIFF)
    print(f"   repartition egale : tau = {np.round(tau_egal, 2)}  cos phi = {np.round(cos_egal, 3)}"
          f"  somme = {cos_egal.sum():.4f}  (optimise : {cos_opt.sum():.4f})")
    assert cos_opt.sum() >= cos_egal.sum() - 1e-9


# =====================================================================================
# Demande impossible
# =====================================================================================
def test_demande_impossible():
    """Si on demande plus que ce que les moteurs peuvent donner : avertissement, et les bornes restent respectees."""
    with pytest.warns(UserWarning):
        tau_ij = allocation(0.0, 10_000.0, V_M, 0.0)          # > 4 r T_max ~ 4000 N.m
    T_max = couple_max_roues(vitesses_moteurs(V_M, 0.0, p))
    print(f"\n===== 8. Demande impossible (tau_G = 10000 N.m) =====\n  tau_ij = {np.round(tau_ij, 2)}  "
          f"T_max = {np.round(T_max, 1)}")
    assert np.all(np.abs(tau_ij) <= T_max + 1e-6)
