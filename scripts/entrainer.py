"""Entraîne le modèle à partir du CSV ADEME et l'écrit sur disque.

    python scripts/entrainer.py data/vehicules.csv

Ce script est le seul endroit où le modèle est entraîné. L'API se contente de
charger l'artefact qu'il produit.
"""

import argparse
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from platform import python_version

from co2.donnees import empreinte
from co2.modele import PARAMETRES, RANDOM_STATE_SPLIT, TEST_SIZE, entrainer, sauvegarder
from co2.preparation import charger, preparer


def main() -> None:
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("csv", type=Path, help="chemin du fichier ADEME")
    parseur.add_argument("--energ", default="ES", help="motorisation (GO ou ES)")
    parseur.add_argument("--sortie", type=Path, default=Path("models/co2.joblib"))
    parseur.add_argument(
        "--experience", help="Expérience MLflow (sinon, aucun enregistrement)"
    )
    parseur.add_argument(
        "--max-iter",
        type=int,
        default=PARAMETRES["max_iter"],
        help="max_iter (défaut : %(default)s)",
    )
    parseur.add_argument(
        "--random-state-split",
        type=int,
        default=RANDOM_STATE_SPLIT,
        help="random_state train/test (défaut : %(default)s)",
    )
    args = parseur.parse_args()

    if args.experience:
        try:
            import mlflow
        except ModuleNotFoundError:
            parseur.error(
                'mlflow n\'est pas installé. Lance : pip install -e ".[suivi]"'
            )

    parametres = PARAMETRES | {"max_iter": args.max_iter}

    donnees = preparer(charger(args.csv), args.energ)
    print(f"{len(donnees)} vehicules {args.energ} apres preparation")

    artefact = entrainer(
        donnees,
        random_state=args.random_state_split,
        parametres=parametres,
    )
    print(artefact.metriques)
    for col, (bas, haut) in artefact.domaine.items():
        print(f"Domaine {col} : {bas:g} a {haut:g}")

    chemin = sauvegarder(artefact, args.sortie)
    print(f"Modele ecrit dans {chemin}")

    if args.experience:
        mlflow.set_experiment(args.experience)
        with mlflow.start_run():
            mlflow.log_params(
                parametres
                | {
                    "empreinte_fichier": empreinte(args.csv),
                    "energ": args.energ,
                    "test_size": TEST_SIZE,
                    "random_state_split": args.random_state_split,
                    "version_numpy": version("numpy"),
                    "version_pandas": version("pandas"),
                    "version_sklearn": version("scikit-learn"),
                    "version_joblib": version("joblib"),
                    "version_python": python_version(),
                }
            )
            mlflow.log_metrics(asdict(artefact.metriques))


if __name__ == "__main__":
    main()
