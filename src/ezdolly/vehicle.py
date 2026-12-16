"""Modèle VEHICLE de l'EZDolly : 4 angles + 4 couples -> (v_m, v_y, psi_dot_m).

Le bloc REÇOIT les angles (rad) et couples moteurs (N.m) des quatre roues
(FL, FR, RL, RR). Il ne calcule ni les angles Double Ackermann, ni
l'allocation des couples, ni les consignes ou les gains des contrôleurs.

Hypothèses : route horizontale, aérodynamique négligée, pas de patinage
longitudinal tant que les forces restent dans la limite d'adhérence,
angles de dérive latérale *faibles* (rigidité de dérive linéaire),
charges verticales identiques et châssis rigide.

L'état interne contient la vitesse longitudinale vx, la vitesse latérale vy
et la vitesse de lacet r. Ces trois vitesses sont renvoyées (vx, vy, r).
Le modèle reste exploratoire : les rigidités, l'adhérence, la résistance
de démarrage et le moment d'inertie sont des hypothèses non identifiées.

Limites : marche avant uniquement ; pas de transfert de charge, suspension,
rotation sur place, ni dynamique transitoire des moteurs. La résistance au
roulement est appliquée une fois le seuil de démarrage dépassé.
"""

from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin, sqrt
from typing import Optional, Sequence, Tuple

G = 9.81
WHEELS = ("FL", "FR", "RL", "RR")


@dataclass(frozen=True)
class VehicleParams:
    # Données du cahier des charges EasyMile.
    mass_kg: float = 4900.0
    wheelbase_m: float = 4.8
    track_m: float = 2.2
    wheel_radius_m: float = 0.24
    gear_ratio: float = 26.0
    body_length_m: float = 6.4
    body_width_m: float = 3.0

    # HYPOTHÈSES : valeurs d'essai à mesurer / confirmer.
    transmission_efficiency: float = 1.0  # transmission idéale
    rolling_resistance_coefficient: float = 0.01  # roulage (sans pente)
    startup_resistance_coefficient: float = 0.02  # seuil F_dem = C_dem * m*g
    cornering_stiffness_front_n_rad: float = 60_000.0  # PAR ROUE avant
    cornering_stiffness_rear_n_rad: float = 60_000.0  # PAR ROUE arrière
    tire_road_mu: float = 0.8  # adhérence supposée, pour limiter les forces
    yaw_inertia_kg_m2: Optional[float] = None  # boîte homogène si None
    low_speed_regularization_m_s: float = 0.5  # valeur purement numérique

    def __post_init__(self) -> None:
        strictly_positive = (
            "mass_kg", "wheelbase_m", "track_m", "wheel_radius_m",
            "gear_ratio", "body_length_m", "body_width_m",
            "cornering_stiffness_front_n_rad",
            "cornering_stiffness_rear_n_rad",
            "tire_road_mu", "low_speed_regularization_m_s",
        )
        for name in strictly_positive:
            value = getattr(self, name)
            if not (isfinite(value) and value > 0):
                raise ValueError(f"{name} doit être strictement positif et fini")

        for name in ("rolling_resistance_coefficient", "startup_resistance_coefficient"):
            value = getattr(self, name)
            if not (isfinite(value) and value >= 0):
                raise ValueError(f"{name} doit être positif ou nul et fini")
        if self.startup_resistance_coefficient < self.rolling_resistance_coefficient:
            raise ValueError("La résistance de démarrage doit être >= résistance au roulement")
        if not (isfinite(self.transmission_efficiency) and
                0 < self.transmission_efficiency <= 1):
            raise ValueError("transmission_efficiency doit appartenir à ]0, 1]")
        if self.yaw_inertia_kg_m2 is not None and not (
            isfinite(self.yaw_inertia_kg_m2) and self.yaw_inertia_kg_m2 > 0
        ):
            raise ValueError("yaw_inertia_kg_m2 doit être strictement positif et fini")

    @property
    def iz_kg_m2(self) -> float:
        """Approximation du moment d'inertie autour de l'axe vertical."""
        if self.yaw_inertia_kg_m2 is not None:
            return self.yaw_inertia_kg_m2
        return self.mass_kg * (self.body_length_m**2 + self.body_width_m**2) / 12

    @property
    def positions_m(self) -> Tuple[Tuple[float, float], ...]:
        """Coordonnées (x, y) des roues : +x avant, +y gauche."""
        x, y = self.wheelbase_m / 2, self.track_m / 2
        return ((x, y), (x, -y), (-x, y), (-x, -y))


def _four_values(values: Sequence[float], name: str) -> Tuple[float, ...]:
    if len(values) != 4:
        raise ValueError(f"{name} doit contenir 4 valeurs, dans l'ordre FL, FR, RL, RR")
    result = tuple(float(x) for x in values)
    if not all(isfinite(x) for x in result):
        raise ValueError(f"{name} contient une valeur non finie")
    return result


class EZDollyVehicle:
    """Le seul bloc VEHICLE.

    Entrées à chaque step : 4 braquages [rad], 4 couples moteur [N.m], dt [s].
    Sorties à chaque step : (vx [m/s], vy [m/s], lacet [rad/s]).
    vy est un état dynamique interne désormais accessible en sortie.
    """

    def __init__(
        self,
        params: Optional[VehicleParams] = None,
        initial_v_m_s: float = 0.0,
        initial_yaw_rate_rad_s: float = 0.0,
        initial_lateral_speed_m_s: float = 0.0,
    ) -> None:
        self.params = params if params is not None else VehicleParams()
        if not isfinite(initial_v_m_s) or initial_v_m_s < 0:
            raise ValueError("initial_v_m_s doit être >= 0 et fini (marche avant)")
        if not all(isfinite(v) for v in (initial_yaw_rate_rad_s, initial_lateral_speed_m_s)):
            raise ValueError("Les états initiaux doivent être finis")
        self.vm = float(initial_v_m_s)
        self.psi_dot_m = float(initial_yaw_rate_rad_s)
        self.vy_m_s = float(initial_lateral_speed_m_s)

    def _forces_and_moment(
        self, angles: Tuple[float, ...], torques: Tuple[float, ...]
    ) -> Tuple[float, float, float]:
        """Efforts globaux (Fx, Fy, Mz) dans le repère du véhicule.

        Une force par roue (Fx local, Fy local) est transformée en (Fx, Fy)
        avec le braquage reçu. Fy local = -C_alpha*alpha, alpha étant la
        direction de la vitesse locale par rapport à l'axe de la roue.
        Pas de géométrie Ackermann : les 4 angles sont des entrées.
        """
        p = self.params
        total_fx = total_fy = total_mz = 0.0
        normal_per_wheel = p.mass_kg * G / 4.0  # sans transfert de charge
        friction_circle_radius = p.tire_road_mu * normal_per_wheel
        traction_scale = p.transmission_efficiency * p.gear_ratio / p.wheel_radius_m

        for i, (delta, motor_torque, (x, y)) in enumerate(
            zip(angles, torques, p.positions_m)
        ):
            # 1. Couple moteur -> force longitudinale dans le repère de la roue.
            f_long = traction_scale * motor_torque
            # Limite d'adhérence indicative : au-delà, le non-patinage
            # est impossible ; le modèle n'inclut pas la dynamique du glissement.
            f_long = max(-friction_circle_radius, min(friction_circle_radius, f_long))

            # 2. Vitesse du centre de la roue dans le repère du châssis.
            v_wheel_x = self.vm - self.psi_dot_m * y
            v_wheel_y = self.vy_m_s + self.psi_dot_m * x
            # Projection dans le repère tourné de la roue, selon delta.
            v_local_x = v_wheel_x * cos(delta) + v_wheel_y * sin(delta)
            v_local_y = -v_wheel_x * sin(delta) + v_wheel_y * cos(delta)

            # 3. Angle de dérive et force latérale de pneu.
            # Régularisation près de l'arrêt : pas de force de dérive créée
            # uniquement par un braquage à vitesse exactement nulle.
            speed_wheel = hypot(v_local_x, v_local_y)
            alpha = atan2(v_local_y, max(v_local_x, p.low_speed_regularization_m_s))
            c_alpha = (p.cornering_stiffness_front_n_rad if i < 2 else
                       p.cornering_stiffness_rear_n_rad)
            factor = min(1.0, speed_wheel / p.low_speed_regularization_m_s)
            f_lat = -c_alpha * alpha * factor

            # Limite combinée traction + virage (modèle d'adhérence simple).
            f_lat_max = sqrt(max(0.0, friction_circle_radius**2 - f_long**2))
            f_lat = max(-f_lat_max, min(f_lat_max, f_lat))

            # 4. Forces en repère véhicule et moment autour du centre.
            fx_i = f_long * cos(delta) - f_lat * sin(delta)
            fy_i = f_long * sin(delta) + f_lat * cos(delta)
            total_fx += fx_i
            total_fy += fy_i
            total_mz += x * fy_i - y * fx_i

        return total_fx, total_fy, total_mz

    def step(
        self,
        delta_ij_rad: Sequence[float],
        tau_ij_nm: Sequence[float],
        dt_s: float,
    ) -> Tuple[float, float, float]:
        """Calcule un pas de simulation et renvoie (vm, vy_m_s, psi_dot_m).

        La résistance au démarrage est un SEUIL, pas une force supplémentaire
        à soustraire en plus du roulement. En roulant, on applique F_rr.
        On ne modélise ni pente ni aérodynamique.
        """
        angles = _four_values(delta_ij_rad, "delta_ij_rad")
        torques = _four_values(tau_ij_nm, "tau_ij_nm")
        if any(abs(a) >= pi / 2 for a in angles):
            raise ValueError("Chaque angle doit être en radians avec |delta| < pi/2")
        if not isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s doit être strictement positif et fini")

        p = self.params
        rolling_force = p.rolling_resistance_coefficient * p.mass_kg * G
        startup_threshold = p.startup_resistance_coefficient * p.mass_kg * G
        # Sous-pas de 1 ms max pour stabilité de l'intégration explicite.
        subdivisions = max(1, int(dt_s / 0.001 + 0.999999))
        h = dt_s / subdivisions

        for _ in range(subdivisions):
            fx, fy, mz = self._forces_and_moment(angles, torques)
            stopped = self.vm <= 1e-10 and abs(self.vy_m_s) <= 1e-10 and abs(self.psi_dot_m) <= 1e-10
            if stopped and fx <= startup_threshold:
                # Sur sol horizontal, avant seuil : aucune mise en mouvement.
                self.vm = self.vy_m_s = self.psi_dot_m = 0.0
                continue

            # Modèle plan : vitesse vx, vitesse latérale vy, lacet r.
            # Repère lié au véhicule -> termes de couplage +r*vy et -r*vx.
            ax = (fx - rolling_force) / p.mass_kg + self.psi_dot_m * self.vy_m_s
            ay = fy / p.mass_kg - self.psi_dot_m * self.vm
            yaw_accel = mz / p.iz_kg_m2

            new_vm = self.vm + h * ax
            self.vm = max(0.0, new_vm)  # scénario de marche avant uniquement
            self.vy_m_s += h * ay
            self.psi_dot_m += h * yaw_accel

            # Au repos : extinction du minuscule bruit d'intégration.
            if self.vm == 0.0 and abs(self.vy_m_s) < 1e-9 and abs(self.psi_dot_m) < 1e-9:
                self.vy_m_s = self.psi_dot_m = 0.0

        return self.vm, self.vy_m_s, self.psi_dot_m
