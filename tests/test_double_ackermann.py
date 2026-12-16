"""Tests unitaires du module double_ackermann.

"""
import math
import unittest
import os
import sys

# Ajoute le dossier src/ au chemin de recherche de Python
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ezdolly.params import VehicleParams
from ezdolly.double_ackermann import DoubleAckermann, EPS


class TestDoubleAckermann(unittest.TestCase):

    def setUp(self):
        # Paramètres réels du véhicule (L = empattement, w = voie)
        self.p = VehicleParams()
        self.ack = DoubleAckermann(self.p)

    # ================= Rayon de braquage =================

    def test_rayon_ligne_droite(self):
        # delta_G = 0 -> rho infini
        self.assertTrue(math.isinf(self.ack.rayon_braquage(0.0)))

    def test_rayon_gauche(self):
        # Équation (1) : rho = (L/2) / tan(delta_G)
        d = math.radians(15)
        self.assertAlmostEqual(self.ack.rayon_braquage(d),
                               (self.p.L / 2) / math.tan(d), places=9)

    def test_rayon_droite_negatif(self):
        # Virage à droite -> rho < 0
        self.assertLess(self.ack.rayon_braquage(math.radians(-15)), 0)

    def test_courbure_inverse_du_rayon(self):
        # kappa = 1/rho
        d = math.radians(12)
        self.assertAlmostEqual(self.ack.courbure(d),
                               1 / self.ack.rayon_braquage(d), places=9)

    # ================= Angles des roues =================

    def test_angles_ligne_droite(self):
        # Les 4 roues restent alignées avec X
        self.assertEqual(self.ack.wheel_angles(0.0), (0.0, 0.0, 0.0, 0.0))

    def test_symetrie_avant_arriere(self):
        # delta_rear = -delta_front
        fl, fr, rl, rr = self.ack.wheel_angles(math.radians(15))
        self.assertAlmostEqual(fl, -rl, places=9)
        self.assertAlmostEqual(fr, -rr, places=9)

    def test_virage_gauche(self):
        # À gauche, FL est la roue intérieure : elle braque plus que FR
        fl, fr, _, _ = self.ack.wheel_angles(math.radians(15))
        self.assertGreater(fl, fr)
        self.assertGreater(fr, 0)

    def test_virage_droite(self):
        # À droite, FR est la roue intérieure : angle plus négatif que FL
        fl, fr, _, _ = self.ack.wheel_angles(math.radians(-15))
        self.assertLess(fr, fl)
        self.assertLess(fl, 0)

    def test_antisymetrie_gauche_droite(self):
        # Braquer à droite = image miroir de braquer à gauche (FL <-> FR, signe inversé)
        d = math.radians(15)
        fl, fr, _, _ = self.ack.wheel_angles(d)
        fl2, fr2, _, _ = self.ack.wheel_angles(-d)
        self.assertAlmostEqual(fl2, -fr, places=9)
        self.assertAlmostEqual(fr2, -fl, places=9)

    # ================= Seuil EPS (test demandé par le prof) =================

    def test_petit_angle(self):
        # |delta_G| < EPS : delta_fl = delta_fr = delta_G exactement
        d = 0.0005
        fl, fr, rl, rr = self.ack.wheel_angles(d)
        self.assertEqual((fl, fr, rl, rr), (d, d, -d, -d))

    def test_seuil_epsilon(self):
        # Sous le seuil : formule simplifiée
        d = 0.5 * EPS
        self.assertEqual(self.ack.wheel_angles(d), (d, d, -d, -d))
        # Au-dessus du seuil : calcul complet, FL != FR
        d = 2 * EPS
        fl, fr, _, _ = self.ack.wheel_angles(d)
        self.assertGreater(fl, fr)

    def test_continuite_au_seuil(self):
        # Pas de saut de valeur quand on franchit EPS (erreur ~ (w/L) * EPS^2)
        a = self.ack.wheel_angles(EPS * 0.999999)[0]
        b = self.ack.wheel_angles(EPS * 1.000001)[0]
        self.assertAlmostEqual(a, b, delta=1e-5)

    # ================= Vérification géométrique =================

    def test_relation_ackermann(self):
        # De (4) et (5) : cot(delta_fr) - cot(delta_fl) = 2 w / L
        fl, fr, _, _ = self.ack.wheel_angles(math.radians(15))
        self.assertAlmostEqual(1 / math.tan(fr) - 1 / math.tan(fl),
                               2 * self.p.w / self.p.L, places=9)

    def test_perpendiculaire_au_CIR(self):
        # Équation (3) : chaque roue est perpendiculaire à la droite reliant le CIR
        # à son centre : tan(delta_ij) = x_i / (rho - y_j)
        d = math.radians(20)
        rho = self.ack.rayon_braquage(d)
        fl, fr, rl, rr = self.ack.wheel_angles(d)
        L, w = self.p.L, self.p.w
        self.assertAlmostEqual(math.tan(fl), (L / 2) / (rho - w / 2), places=9)
        self.assertAlmostEqual(math.tan(fr), (L / 2) / (rho + w / 2), places=9)
        self.assertAlmostEqual(math.tan(rl), -(L / 2) / (rho - w / 2), places=9)
        self.assertAlmostEqual(math.tan(rr), -(L / 2) / (rho + w / 2), places=9)

    def test_formes_4_et_6_equivalentes(self):
        # Les formes (4)/(5) avec cot et (6) avec tan donnent les mêmes angles
        d = math.radians(25)
        cot = 1 / math.tan(d)
        k = self.p.w / self.p.L
        fl, fr, _, _ = self.ack.wheel_angles(d)
        self.assertAlmostEqual(fl, math.atan(1 / (cot - k)), places=9)
        self.assertAlmostEqual(fr, math.atan(1 / (cot + k)), places=9)

    # ================= Domaine de validité =================

    def test_hors_domaine(self):
        # Au-delà de atan(L/w), le braquage est impossible -> ValueError
        with self.assertRaises(ValueError):
            self.ack.wheel_angles(self.ack.delta_max() + 1e-3)
        with self.assertRaises(ValueError):
            self.ack.wheel_angles(-self.ack.delta_max() - 1e-3)

    def test_juste_dans_le_domaine(self):
        # Juste en dessous de la limite : pas d'erreur, angle < 90 deg
        fl, fr, _, _ = self.ack.wheel_angles(self.ack.delta_max() - 1e-3)
        self.assertLess(abs(fl), math.pi / 2)

    # ================= Vitesses des roues =================

    def test_vitesses_ligne_droite(self):
        # En ligne droite, toutes les roues vont à la vitesse v
        for s in self.ack.wheel_speeds(2.0, 0.0):
            self.assertAlmostEqual(s, 2.0, places=9)

    def test_vitesses_roue_interieure_plus_lente(self):
        # Virage à gauche : roues gauches (intérieures) plus lentes que les droites,
        # et avant/arrière de même côté à la même vitesse (symétrie)
        fl, fr, rl, rr = self.ack.wheel_speeds(2.0, math.radians(15))
        self.assertLess(fl, fr)
        self.assertAlmostEqual(fl, rl, places=9)
        self.assertAlmostEqual(fr, rr, places=9)

    def test_vitesses_egales_distance_au_CIR(self):
        # v_ij = (v / rho) * distance(CIR, roue)
        d = math.radians(15)
        v = 1.5
        rho = self.ack.rayon_braquage(d)
        fl = self.ack.wheel_speeds(v, d)[0]
        R = math.hypot(self.p.L / 2, rho - self.p.w / 2)
        self.assertAlmostEqual(fl, v / rho * R, places=9)


if __name__ == "__main__":
    unittest.main()