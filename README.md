# EasyMile_BEI - EZDolly : repartition vectorielle du couple

Projet BEI (INP-ENSEEIHT / EasyMile). Chaine : consigne (v, delta_G) -> double Ackermann -> yaw controller (PI)
-> allocation (cos phi) -> vehicule (lacet).

Chacun travaille sur sa propre partie (son fichier dans `src/ezdolly/` et son fichier de test dans `tests/`).
Tout le monde partage le meme `params.py` pour le moment.

## Structure du projet

    EasyMile_BEI/
    |-- src/ezdolly/
    |   |-- __init__.py      rend le dossier importable (from ezdolly.params import ...)
    |   `-- params.py        parametres du vehicule PARTAGES (ne modifier qu'apres accord de l'equipe)
    |-- data/                donnees Excel (Donnees_BEI_2025.xlsx)
    |-- tests/               un fichier test_*.py par partie
    |-- pyproject.toml       configuration du projet
    `-- requirements.txt     dependances

## Installation (environnement virtuel)

Linux / macOS :

    ./setup.sh && source .venv/bin/activate

Windows (PowerShell) :

    .\setup.ps1

A la main : `python -m venv .venv`, activer, puis `pip install -r requirements.txt` et `pip install -e .`

## Utilisation

Dans ton fichier : `from ezdolly.params import VehicleParams, WHEELS`

Lancer les tests : `python -m pytest -q`

## Conventions
Ordre des roues : FL, FR, RL, RR. r = 26 (reduction), R_w = 0.24 m (rayon de roue), rho = rayon de virage.
x vers l'avant, y vers la gauche, psi_dot > 0 a gauche.
