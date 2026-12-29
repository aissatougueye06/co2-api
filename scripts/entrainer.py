"""Entraîne le modèle à partir du CSV ADEME et l'écrit sur disque.

    python scripts/entrainer.py data/vehicules.csv

Ce script est le seul endroit où le modèle est entraîné. L'API se contente de
charger l'artefact qu'il produit.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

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
    args = parseur.parse_args()

    donnees = preparer(charger(args.csv), args.energ)
    print(f"{len(donnees)} vehicules {args.energ} apres preparation")

    artefact = entrainer(donnees)
    print(artefact.metriques)
    for col, (bas, haut) in artefact.domaine.items():
        print(f"Domaine {col} : {bas:g} a {haut:g}")

    chemin = sauvegarder(artefact, args.sortie)
    print(f"Modele ecrit dans {chemin}")

    if args.experience:
        import mlflow

        mlflow.set_experiment(args.experience)
        with mlflow.start_run():
            mlflow.log_params(PARAMETRES)
            mlflow.log_params(
                {
                    "empreinte_fichier": empreinte(args.csv),
                    "energ": args.energ,
                    "test_size": TEST_SIZE,
                    "random_state_split": RANDOM_STATE_SPLIT,
                }
            )
            (mlflow.log_metrics(asdict(artefact.metriques)),)


if __name__ == "__main__":
    main()
