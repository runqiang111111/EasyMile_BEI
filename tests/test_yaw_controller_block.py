"""Test du yaw controller en boucle fermee sur un modele de lacet simple.

Le controleur vient de yaw_controller.py et les parametres communs (vehicule, controleur) de params.py :
ils ne sont pas redefinis ici (pourquoi : on teste exactement le bloc qui sera branche dans la chaine
complete). Seuls les parametres propres a cette simulation (SimParams) sont definis dans ce fichier.

Modele de lacet utilise pour fermer la boucle (propre au test, ce n'est pas le vehicule complet) :
    Iz(m) * psi_ddot = M_G(t - theta)                     (integrateur 1/(Iz s) + retard theta)

Scenarios : 1. ligne droite, 2a/2b. cercle gauche/droite (echelon de braquage), 3. chicane.

Usage :
    python test_yaw_controller.py                         # parametres par defaut de params.py
    python test_yaw_controller.py --v 3 --delta 12 --mass 11900 --Tc 0.3 --tauG 800 --show
    pytest test_yaw_controller.py                         # verifications automatiques
"""
import argparse
from collections import deque
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

try:
    from ezdolly.params import VehicleParams, YawControlParams
    from ezdolly.yaw_controller import YawController, M_max
except ModuleNotFoundError:
    # package not installed in the venv (pip install -e .): use src/ directly
    # (why: lets you run the file with "python tests/..." even without the install)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from ezdolly.params import VehicleParams, YawControlParams
    from ezdolly.yaw_controller import YawController, M_max


# =====================================================================================
# 0. PARAMETRES PROPRES A CETTE SIMULATION (pas dans params.py : ils ne servent qu'ici)
# =====================================================================================
@dataclass
class SimParams:
    v: float = 10 / 3.6               # vitesse longitudinale [m/s] (constante pendant le scenario)
    mass: Optional[float] = None      # masse REELLE du vehicule simule [kg] (None => m_design ;
                                      #   la changer sans changer mass_design teste la robustesse)
    tau_G: float = 0.0                # couple d'avance total demande aux roues [N.m]
                                      #   (reduit la marge laissee au moment de lacet M_G)
    delta_deg: float = 15.0           # braquage |delta_G| des scenarios cercle [deg]
    t_steer: float = 2.0              # instant de l'echelon de braquage [s] (laisse voir l'etat initial)
    T: float = 14.0                   # duree de la simulation [s]


# =====================================================================================
# 1. MODELE DE LACET (pour fermer la boucle)
# =====================================================================================
class YawPlant:
    """Iz * psi_ddot = M(t - theta), integre avec le pas Ts du controleur."""

    def __init__(self, veh: VehicleParams, ctl: YawControlParams, mass):
        self.Iz = veh.Iz(mass)
        self.dt = ctl.Ts
        n = max(1, int(round(veh.theta / ctl.Ts)))      # retard theta = n pas de temps
        self.buf = deque([0.0] * n, maxlen=n)
        self.psid = 0.0

    def step(self, M):
        M_delayed = self.buf[0]
        self.buf.append(M)
        self.psid += M_delayed / self.Iz * self.dt
        return self.psid


# =====================================================================================
# 2. SCENARIOS : chaque scenario renvoie delta_G(t) [rad]
# =====================================================================================
def scenario_straight(sim: SimParams):
    """1. Sans braquage : delta_G = 0."""
    return lambda t: 0.0 * t


def scenario_circle(sign):
    """2. Cercle : echelon de braquage +-delta_deg a t_steer (sign = +1 gauche, -1 droite)."""
    def make(sim: SimParams):
        return lambda t: np.where(t >= sim.t_steer, sign * np.deg2rad(sim.delta_deg), 0.0)
    return make


def scenario_chicane(sim: SimParams):
    """3. Courbure quelconque : sinusoide de periode 6 s, amplitude delta_deg atteinte en rampe sur 2 s
    (la rampe evite un echelon de derivee qui saturerait inutilement le moment)."""
    A = np.deg2rad(sim.delta_deg)
    t0 = sim.t_steer
    return lambda t: A * np.clip((t - t0) / 2.0, 0, 1) * np.sin(2 * np.pi * (t - t0) / 6.0) * (t >= t0)


def default_scenarios(sim: SimParams):
    d = sim.delta_deg
    return {
        "1. Sans braquage (delta_G = 0)": scenario_straight,
        f"2a. Cercle gauche (delta_G = +{d:g} deg)": scenario_circle(+1),
        f"2b. Cercle droite (delta_G = -{d:g} deg)": scenario_circle(-1),
        "3. Courbure quelconque (chicane)": scenario_chicane,
    }


# =====================================================================================
# 3. SIMULATION + INDICATEURS
# =====================================================================================
def simulate(delta_fn, veh: VehicleParams, ctl: YawControlParams, sim: SimParams):
    mass = sim.mass if sim.mass is not None else veh.m_design
    t = np.arange(0.0, sim.T, ctl.Ts)
    delta = np.asarray(delta_fn(t), float) * np.ones_like(t)
    ctrl, plant = YawController(veh, ctl), YawPlant(veh, ctl, mass)
    out = {k: np.zeros_like(t) for k in ("psid_ref", "psid", "M", "Mmax")}
    psid = 0.0
    for k in range(len(t)):
        M, ref = ctrl.update(sim.v, delta[k], psid, sim.tau_G)
        psid = plant.step(M)
        out["psid_ref"][k], out["psid"][k], out["M"][k] = ref, psid, M
        out["Mmax"][k] = M_max(veh, sim.tau_G)
    out.update(t=t, delta=delta, Kp=ctrl.Kp, Ki=ctrl.Ki, mass=mass)
    return out


def run_scenarios(veh=None, ctl=None, sim=None, scenarios=None):
    veh, ctl, sim = veh or VehicleParams(), ctl or YawControlParams(), sim or SimParams()
    scenarios = scenarios or default_scenarios(sim)
    return {name: simulate(make(sim), veh, ctl, sim) for name, make in scenarios.items()}


def metrics(res, ctl: YawControlParams):
    """Pic de M_G, duree de saturation, erreur RMS de lacet, depassement."""
    M, Mm, ref, y, t = res["M"], res["Mmax"], res["psid_ref"], res["psid"], res["t"]
    sat = np.sum(np.abs(M) >= Mm - 1e-6) * ctl.Ts if ctl.saturate else 0.0
    peak_ref = np.max(np.abs(ref))
    over = (np.max(np.abs(y)) / peak_ref - 1) * 100 if peak_ref > 1e-9 else 0.0
    return dict(M_pic=float(np.max(np.abs(M))), t_sat=float(sat),
                err_rms=float(np.sqrt(np.mean((ref - y) ** 2))), depassement_pct=float(over))


# =====================================================================================
# 4. TRACE
# =====================================================================================
def plot_results(results, ctl: YawControlParams, sim: SimParams, filename="yaw_controller_scenarios.png", show=False):
    import matplotlib.pyplot as plt
    n = len(results)
    fig, axs = plt.subplots(3, n, figsize=(4.2 * n, 8.5), sharex=True)
    axs = np.atleast_2d(axs).reshape(3, n)
    first = next(iter(results.values()))
    for j, (name, r) in enumerate(results.items()):
        t = r["t"]
        axs[0, j].plot(t, np.rad2deg(r["delta"]), "C2"); axs[0, j].set_title(name, fontsize=9)
        axs[1, j].plot(t, np.rad2deg(r["psid_ref"]), "k--", label="consigne $\\dot\\psi^*$")
        axs[1, j].plot(t, np.rad2deg(r["psid"]), "C0", label="mesure $\\dot\\psi$")
        axs[2, j].plot(t, r["M"] / 1e3, "C3", label="$M_G^*$ (sortie du bloc)")
        if ctl.saturate:
            axs[2, j].plot(t, r["Mmax"] / 1e3, "r:", lw=1, label="$\\pm M_{max}$")
            axs[2, j].plot(t, -r["Mmax"] / 1e3, "r:", lw=1)
        m = metrics(r, ctl)
        axs[2, j].text(0.98, 0.04, f"pic {m['M_pic']/1e3:.1f} kN.m\nsat. {m['t_sat']:.2f} s",
                       transform=axs[2, j].transAxes, ha="right", va="bottom", fontsize=8, bbox=dict(fc="w", ec="0.8"))
        axs[2, j].set_xlabel("t [s]")
    axs[0, 0].set_ylabel("$\\delta_G$ [deg]"); axs[1, 0].set_ylabel("lacet [deg/s]"); axs[2, 0].set_ylabel("$M_G$ [kN.m]")
    axs[1, 0].legend(fontsize=8); axs[2, 0].legend(fontsize=8, loc="upper left")
    for a in axs.ravel():
        a.grid(alpha=0.3)
    fig.suptitle(f"Yaw controller : v = {sim.v*3.6:.1f} km/h, m = {first['mass']:.0f} kg, $\\tau_G$ = {sim.tau_G:.0f} N.m, "
                 f"Tc = {ctl.Tc} s, Kp = {first['Kp']:.3g}, Ki = {first['Ki']:.3g}", fontsize=10)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    if show:
        plt.show()
    return fig


# =====================================================================================
# 5. VERIFICATIONS AUTOMATIQUES (pytest)
# =====================================================================================
def test_straight_gives_zero_moment():
    """Sans braquage et sans perturbation, le bloc ne doit demander aucun moment."""
    r = run_scenarios(scenarios={"droit": scenario_straight})["droit"]
    assert np.max(np.abs(r["M"])) < 1e-9


def test_circle_tracks_reference():
    """Sur un cercle, le lacet doit rejoindre la consigne (erreur finale < 1 %)."""
    r = run_scenarios(scenarios={"cercle": scenario_circle(+1)})["cercle"]
    assert abs(r["psid"][-1] - r["psid_ref"][-1]) < 0.01 * abs(r["psid_ref"][-1])


def test_left_right_symmetric():
    """Cercle droite = oppose exact du cercle gauche (convention de signe respectee)."""
    res = run_scenarios(scenarios={"g": scenario_circle(+1), "d": scenario_circle(-1)})
    assert np.allclose(res["g"]["M"], -res["d"]["M"])


def test_saturation_respected():
    """Avec un fort couple d'avance, |M_G| ne doit jamais depasser M_max."""
    sim = SimParams(tau_G=3000.0)
    r = run_scenarios(sim=sim, scenarios={"cercle": scenario_circle(+1)})["cercle"]
    assert np.all(np.abs(r["M"]) <= r["Mmax"] + 1e-9)


# =====================================================================================
# 6. LIGNE DE COMMANDE (les options non donnees gardent les valeurs de params.py)
# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description="Test du yaw controller sur differents scenarios")
    ap.add_argument("--v", type=float, help="vitesse [km/h]")
    ap.add_argument("--delta", type=float, help="braquage |delta_G| [deg]")
    ap.add_argument("--mass", type=float, help="masse reelle du vehicule simule [kg]")
    ap.add_argument("--mass_design", type=float, help="masse de reglage des gains [kg]")
    ap.add_argument("--tauG", type=float, help="couple d'avance total [N.m] (reduit M_max)")
    ap.add_argument("--Tc", type=float, help="constante de temps visee [s]")
    ap.add_argument("--Kp", type=float); ap.add_argument("--Ki", type=float)
    ap.add_argument("--no-sat", action="store_true", help="desactiver la saturation")
    ap.add_argument("--T", type=float, help="duree [s]")
    ap.add_argument("--out", default="yaw_controller_scenarios.png"); ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    def given(**kw):                   # ne garde que les options passees en ligne de commande
        return {k: v for k, v in kw.items() if v is not None}

    veh = VehicleParams()
    ctl = replace(YawControlParams(), **given(Tc=a.Tc, mass_design=a.mass_design, Kp=a.Kp, Ki=a.Ki),
                  saturate=not a.no_sat)
    sim = replace(SimParams(), **given(v=None if a.v is None else a.v / 3.6, mass=a.mass, tau_G=a.tauG,
                                       delta_deg=a.delta, T=a.T))

    results = run_scenarios(veh, ctl, sim)
    first = next(iter(results.values()))
    print(f"Kp = {first['Kp']:.4g} N.m.s/rad, Ki = {first['Ki']:.4g} N.m/rad, "
          f"M_max = {M_max(veh, sim.tau_G)/1e3:.2f} kN.m")
    for name, r in results.items():
        m = metrics(r, ctl)
        print(f"{name:40s} pic M_G = {m['M_pic']/1e3:6.2f} kN.m | saturation {m['t_sat']:.2f} s | "
              f"depassement {m['depassement_pct']:5.1f} % | erreur RMS {m['err_rms']:.4f} rad/s")
    plot_results(results, ctl, sim, a.out, a.show)
    print("figure :", a.out)


if __name__ == "__main__":
    import sys
    import matplotlib
    if "--show" not in sys.argv:       # pas de fenetre => backend sans affichage (marche aussi sans ecran)
        matplotlib.use("Agg")
    main()