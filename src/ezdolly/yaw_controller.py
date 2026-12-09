"""Bloc 2 : controleur de lacet (yaw controller).

Entrees : vitesse v [m/s], braquage de l'essieu equivalent delta_G [rad], vitesse de lacet mesuree psi_dot_m [rad/s],
          couple d'avance total tau_G [N.m] (optionnel, pour la saturation)
Sortie  : moment de lacet M_G* [N.m] (envoye ensuite au bloc d'allocation)

Chaine du bloc :
    psi_dot* = 2 v tan(delta_G) / L                       (double Ackermann : consigne de lacet)
    e        = psi_dot* - psi_dot_m
    M_G*     = sat( Kp e + Ki * int(e) )                  (PI + anti-windup par integration conditionnelle)
    M_max    = w/(2 R_w) * (4 r eta tau_nom - |tau_G|)    (saturation : couple restant apres l'avance)

Reglage SIMC pour le procede 1/(Iz s) avec retard theta :
    Kp = Iz / (Tc + theta),   Ki = Iz / (4 (Tc + theta)^2)

Utilisation :
    from params import VehicleParams, YawControlParams
    from yaw_controller import YawController
    ctrl = YawController(VehicleParams(), YawControlParams())
    M_G, psid_ref = ctrl.update(v, delta_G, psid_meas, tau_G)   # a appeler toutes les Ts secondes
"""
import numpy as np

try:                                   # import dans le package (src/...)
    from .params import VehicleParams, YawControlParams
except ImportError:                    # import en script, fichiers dans le meme dossier
    from params import VehicleParams, YawControlParams


def yaw_rate_ref(v, delta_G, veh: VehicleParams):
    """Consigne de lacet psi_dot* = v / rho = 2 v tan(delta_G) / L [rad/s]
    (double Ackermann : les deux essieux braquent, d'ou le facteur 2 par rapport a v tan(delta)/L)."""
    return 2.0 * v * np.tan(delta_G) / veh.L


def M_max(veh: VehicleParams, tau_G=0.0):
    """Moment de lacet maximal [N.m] encore realisable quand l'avance consomme |tau_G|
    (le couple restant est reparti +/- entre cote gauche et droit, bras de levier w/2, force = couple / R_w)."""
    return max(0.0, veh.w / (2 * veh.R_w) * (veh.tau_wheels_max - abs(tau_G)))


def simc_gains(veh: VehicleParams, ctl: YawControlParams):
    """Gains PI (Kp [N.m.s/rad], Ki [N.m/rad]) par la regle SIMC, sauf si Kp/Ki sont imposes dans ctl."""
    m = ctl.mass_design if ctl.mass_design is not None else veh.m_design
    Iz = veh.Iz(m)
    Kp = Iz / (ctl.Tc + veh.theta)
    Ki = Iz / (4.0 * (ctl.Tc + veh.theta) ** 2)
    return (ctl.Kp if ctl.Kp is not None else Kp), (ctl.Ki if ctl.Ki is not None else Ki)


class YawController:
    """PI de vitesse de lacet avec saturation +-M_max et anti-windup (integration conditionnelle)."""

    def __init__(self, veh: VehicleParams = None, ctl: YawControlParams = None):
        self.veh = veh if veh is not None else VehicleParams()
        self.ctl = ctl if ctl is not None else YawControlParams()
        self.Kp, self.Ki = simc_gains(self.veh, self.ctl)
        self.I = 0.0                   # integrale de l'erreur [rad]

    def reset(self):
        """Remet l'integrateur a zero (a appeler entre deux scenarios)."""
        self.I = 0.0

    def step(self, psid_ref, psid_meas, tau_G=0.0):
        """Un pas du PI : erreur de lacet -> M_G* [N.m]."""
        e = psid_ref - psid_meas
        u = self.Kp * e + self.Ki * self.I
        if self.ctl.saturate:
            Mm = M_max(self.veh, tau_G)
            M = float(np.clip(u, -Mm, Mm))
        else:
            M = float(u)
        # anti-windup : on n'integre pas quand la sortie sature dans le sens de l'erreur
        # (sinon l'integrale grossit pour rien et provoque un gros depassement en sortie de saturation)
        if M == u or (u - M) * e < 0:
            self.I += e * self.ctl.Ts
        return M

    def update(self, v, delta_G, psid_meas, tau_G=0.0):
        """Bloc complet : (v, delta_G, psi_dot mesure, tau_G) -> (M_G*, psi_dot*)."""
        ref = yaw_rate_ref(v, delta_G, self.veh)
        return self.step(ref, psid_meas, tau_G), ref