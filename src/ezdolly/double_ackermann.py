"""Cinématique du double Ackermann (véhicule à 4 roues directrices symétriques).

Repère lié au véhicule : origine en G, axe X vers l'avant, axe Y vers la gauche.
Convention : delta_G > 0 = virage à gauche.
Tous les angles sont mesurés par rapport à l'axe longitudinal X.
Ordre des roues partout dans le code : FL, FR, RL, RR.

Équations utilisées (numérotation du PDF) :
    (1) rho = L / (2 tan delta_G)                    rayon de courbure de G
    (6) tan delta_fl = tan(delta_G) / (1 - (w/L) tan(delta_G))
        tan delta_fr = tan(delta_G) / (1 + (w/L) tan(delta_G))
    (7) delta_rl = -delta_fl ,  delta_rr = -delta_fr  (braquage arrière opposé)
    (8) v_ij = v * sqrt((x_i k)^2 + (1 - y_j k)^2)    avec k = 1/rho
"""
import math
from .params import VehicleParams

# Seuil de braquage [rad] : si |delta_G| < EPS, on considère que le véhicule
# roule en ligne droite. Dans ce cas rho = infini et delta_fl = delta_fr = delta_G
# (on évite ainsi la division par une tangente quasi nulle).
EPS = 1e-3


def max_steering_angle(p: VehicleParams) -> float:
    """Braquage maximal |delta_G| [rad] = atan(L/w).

    Au-delà, le dénominateur 1 - (w/L) tan(delta_G) de l'équation (6) devient
    négatif : le CIR passerait entre les roues, ce qui est impossible physiquement.
    """
    return math.atan(p.L / p.w)


def _check_domain(delta_G: float, p: VehicleParams) -> None:
    """Refuse un braquage hors du domaine de validité (voir max_steering_angle)."""
    if abs(math.tan(delta_G)) * p.w / p.L >= 1.0:
        raise ValueError(
            f"delta_G = {math.degrees(delta_G):.1f} deg hors domaine : "
            f"|delta_G| doit rester < {math.degrees(max_steering_angle(p)):.1f} deg")


def turning_radius(delta_G: float, p: VehicleParams) -> float:
    """Rayon de courbure rho de la trajectoire de G (signé). Équation (1).

    rho > 0 : virage à gauche, rho < 0 : virage à droite, rho = inf : ligne droite.
    """
    if abs(delta_G) < EPS:           #  angle trop petit -> ligne droite
        return math.inf
    return p.L / (2.0 * math.tan(delta_G))


def curvature(delta_G: float, p: VehicleParams) -> float:
    """Courbure kappa = 1/rho = 2 tan(delta_G) / L.

    Écrite directement (sans passer par rho) pour ne pas avoir de division par infini.
    """
    return 2.0 * math.tan(delta_G) / p.L


def wheel_angles(delta_G: float, p: VehicleParams):
    """Angles de braquage (FL, FR, RL, RR) en radians. Équations (6) et (7)."""
    if abs(delta_G) < EPS:
        # Ligne droite : les deux roues avant braquent comme la consigne
        fl = fr = delta_G
    else:
        # Virage : on vérifie que le braquage est réalisable
        _check_domain(delta_G, p)
        t = math.tan(delta_G)        # t = tan(delta_G)
        k = p.w / p.L                # k = w / L
        # Équation (6) : tan(delta) = N / D  ->  delta = atan2(N, D)
        fl = math.atan2(t, 1.0 - k * t)   # roue avant gauche (intérieure si delta_G > 0)
        fr = math.atan2(t, 1.0 + k * t)   # roue avant droite (extérieure si delta_G > 0)
    #  l'essieu arrière braque à l'opposé de l'avant
    return fl, fr, -fl, -fr


def wheel_speeds(v: float, delta_G: float, p: VehicleParams):
    """Vitesses linéaires (FL, FR, RL, RR) en m/s pour une vitesse v au point G. Éq. (8).

    Chaque roue tourne autour du CIR à la même vitesse angulaire que G : sa vitesse
    est proportionnelle à sa distance au CIR. La roue intérieure va donc moins vite.
    """
    _check_domain(delta_G, p)
    kap = curvature(delta_G, p)
    # Positions des centres de roues (x, y) dans le repère du véhicule
    xs = (p.L / 2, p.L / 2, -p.L / 2, -p.L / 2)
    ys = (p.w / 2, -p.w / 2, p.w / 2, -p.w / 2)
    # v_ij = |v| * sqrt((x_i * kappa)^2 + (1 - y_j * kappa)^2)
    return tuple(abs(v) * math.hypot(x * kap, 1.0 - y * kap) for x, y in zip(xs, ys))


class DoubleAckermann:
    """Enveloppe objet des fonctions ci-dessus (mémorise les paramètres du véhicule)."""

    def __init__(self, p: VehicleParams):
        self.p = p

    def rayon_braquage(self, delta_G):
        return turning_radius(delta_G, self.p)

    def courbure(self, delta_G):
        return curvature(delta_G, self.p)

    def wheel_angles(self, delta_G):
        return wheel_angles(delta_G, self.p)

    def wheel_speeds(self, v, delta_G):
        return wheel_speeds(v, delta_G, self.p)

    def delta_max(self):
        return max_steering_angle(self.p)