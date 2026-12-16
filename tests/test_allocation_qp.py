"""Tests du bloc allocation QP (version 2).   Pour voir les resultats :  pytest tests/test_allocation_qp.py -s"""
import numpy as np
import pytest
from ezdolly.params import VehicleParams
from ezdolly.double_ackermann import wheel_angles
from ezdolly.allocation import matrice_B, cos_phi_roues, cos_phi
from ezdolly.allocation_qp import AllocationQP, allocation_qp, forme_canonique

p = VehicleParams()
V_M = 10 / 3.6
TAU_G = 200.0
M_G = 300.0
DELTA = np.deg2rad(10)


def lancer(titre, bloc, M_G_star, tau_G, v_m, delta_G_star, afficher=True):
    """Appelle le bloc, affiche entrees / sorties / cos phi de chaque roue. Renvoie (tau_ij, S)."""
    tau_ij = bloc(M_G_star, tau_G, v_m, delta_G_star)
    d = bloc.dernier
    cos_ij = cos_phi_roues(tau_ij, d["omega_ij"])
    tau_G_obtenu, M_obtenu = matrice_B(np.array(wheel_angles(delta_G_star, p)), p) @ tau_ij
    if afficher:
        print(f"\n===== {titre} =====")
        print(f"ENTREES : v_m = {v_m * 3.6:.1f} km/h | tau_G = {tau_G:.0f} N.m | "
              f"M_G_star = {M_G_star:.0f} N.m | delta_G_star = {np.rad2deg(delta_G_star):.1f} deg")
        print("  roue | vitesse moteur | T_max | tau* (pic) | tau_ij  | cos phi")
        for nom, w, tm, ts, t, c in zip(("FL", "FR", "RL", "RR"), d["omega_ij"], d["T_max"],
                                        d["tau_star"], tau_ij, cos_ij):
            print(f"  {nom}   | {w:7.0f} tr/min | {tm:5.1f} | {ts:10.1f} | {t:7.2f} | "
                  + (f"{c:.3f}" if t != 0 else "standby"))
        print(f"SORTIES : tau_G obtenu = {tau_G_obtenu:.1f} (demande {tau_G:.0f}) | "
              f"M_z obtenu = {M_obtenu:.1f} (demande {M_G_star:.0f}) | ecart S = {np.round(d['S'], 2)}")
    # toujours : bornes respectees et B tau + S = V
    assert np.all(tau_ij >= d["borne_bas"] - 1e-6) and np.all(tau_ij <= d["borne_haut"] + 1e-6)
    np.testing.assert_allclose([tau_G_obtenu, M_obtenu] + d["S"], [tau_G, M_G_star], rtol=1e-5, atol=1e-3)
    return tau_ij, d["S"]


# ------------------------------------------------------------ la forme canonique est juste
@pytest.mark.parametrize("omega", [1437, 2874, 4310])
def test_forme_canonique(omega):
    """-beta3 (tau - tau*)^2 + n_min doit redonner exactement n = 1 - cos phi."""
    W, tau_star, n_min = forme_canonique(omega, "Efficiency Orig")
    for tau in [0.0, 5.0, 20.0, 40.0]:
        assert W * (tau - tau_star) ** 2 + n_min == pytest.approx(1 - cos_phi(tau, omega))


# ------------------------------------------------------------ les 4 situations
def test_tout_droit():
    tau_ij, S = lancer("1. Tout droit", AllocationQP(), 0.0, TAU_G, V_M, 0.0)
    np.testing.assert_allclose(S, 0, atol=1e-3)                 # pas de saturation
    assert tau_ij[2] == 0 and tau_ij[3] == 0                    # c avant < c arriere -> traction


def test_virage_gauche():
    tau_ij, S = lancer("2. Virage a gauche", AllocationQP(), M_G, TAU_G, V_M, DELTA)
    np.testing.assert_allclose(S, 0, atol=1e-3)


def test_virage_droite():
    tau_ij, S = lancer("3. Virage a droite", AllocationQP(), -M_G, TAU_G, V_M, -DELTA)
    gauche = allocation_qp(M_G, TAU_G, V_M, DELTA)
    np.testing.assert_allclose(tau_ij, gauche[[1, 0, 3, 2]], atol=1e-3)   # miroir du virage a gauche


def test_trajet_quelconque():
    """Demarrage fort -> tout droit -> virage a gauche -> sortie. Le bloc garde sa memoire (dt = 0.01 s)."""
    bloc = AllocationQP(dt=0.01)
    t = np.arange(0, 12, 0.01)
    delta = np.deg2rad(np.interp(t, [0, 2, 4, 7, 9, 12], [0, 0, 12, 12, 0, 0]))
    M = M_G * delta / DELTA
    tau_G = np.interp(t, [0, 1.5, 2.5, 12], [2500, 2500, TAU_G, TAU_G])
    print("\n===== 4. Trajet quelconque (dt = 0.01 s, un point affiche toutes les 0.5 s) =====")
    print("  t [s] | tau_G | delta | M_G  | tau FL, FR, RL, RR [N.m]      | cos phi FL, FR, RL, RR  | ecart S")
    tau_prec = None
    for k, (ti, d, m, tg) in enumerate(zip(t, delta, M, tau_G)):
        tau_ij, S = lancer("", bloc, m, tg, V_M, d, afficher=False)
        if tau_prec is not None:                                 # 3e contrainte : pas de saut
            assert np.all(np.abs(tau_ij - tau_prec) <= bloc.dtau_max * bloc.dt + 1e-6)
        tau_prec = tau_ij
        if k % 50 == 0:
            cos_ij = cos_phi_roues(tau_ij, bloc.dernier["omega_ij"])
            taus = " ".join(f"{x:6.2f}" for x in tau_ij)
            coss = " ".join(f"{c:5.3f}" if x != 0 else "  -  " for x, c in zip(tau_ij, cos_ij))
            print(f"  {ti:5.1f} | {tg:5.0f} | {np.rad2deg(d):5.1f} | {m:4.0f} | {taus} | {coss} | {np.round(S, 1)}")


# ------------------------------------------------------------ penalisation L1 : choix du mode
def test_fort_couple_arriere_aide():
    """A fort couple, l'avant ne suffit plus a bien faire : les moteurs arriere aident."""
    tau_ij, _ = lancer("5. Fort couple (10 km/h, 2500 N.m)", AllocationQP(), 0.0, 2500.0, V_M, 0.0)
    assert np.all(tau_ij[2:] > 0)
    assert np.all(tau_ij[:2] > tau_ij[2:])                      # l'avant reste prefere


def test_preferer_propulsion():
    """En inversant les poids c, on prefere l'arriere."""
    tau_ij, _ = lancer("6. Poids inverses (prefere la propulsion)", AllocationQP(c_ij=(0.7, 0.7, 0.3, 0.3)),
                       0.0, TAU_G, V_M, 0.0)
    assert tau_ij[0] == 0 and tau_ij[1] == 0


# ------------------------------------------------------------ saturation : variable d'ecart S
def test_saturation():
    """Demande impossible : les moteurs sont a T_max et S mesure ce qui manque (pas de plantage)."""
    bloc = AllocationQP()
    tau_ij, S = lancer("7. Saturation (10000 N.m)", bloc, 0.0, 10_000.0, V_M, 0.0)
    np.testing.assert_allclose(tau_ij, bloc.dernier["T_max"], atol=1e-3)  # tous les moteurs a T_max
    assert S[0] > 5000                                          # il manque ~6000 N.m


# ------------------------------------------------------------ pas de saut de couple
def test_pas_de_saut():
    """Echelon de demande 200 -> 2500 N.m : le couple monte d'au plus dtau_max * dt par pas,
    et S compense pendant la montee puis revient a 0."""
    bloc = AllocationQP(dt=0.01, dtau_max=100.0)                # 1 N.m max par pas
    lancer("8a. Avant l'echelon", bloc, 0.0, 200.0, V_M, 0.0)
    tau_1, S_1 = lancer("8b. Juste apres l'echelon (1 pas)", bloc, 0.0, 2500.0, V_M, 0.0)
    assert S_1[0] > 1000                                        # le couple ne peut pas suivre tout de suite
    for _ in range(60):                                         # 0.6 s plus tard
        tau_ij, S = lancer("", bloc, 0.0, 2500.0, V_M, 0.0, afficher=False)
    lancer("8c. 0.6 s apres l'echelon", bloc, 0.0, 2500.0, V_M, 0.0)
    np.testing.assert_allclose(bloc.dernier["S"], 0, atol=1e-3)
