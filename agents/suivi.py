import os
os.environ.setdefault('MLFLOW_HTTP_REQUEST_MAX_RETRIES', '0')
os.environ.setdefault('MLFLOW_HTTP_REQUEST_TIMEOUT', '5')
import os
import time

MLFLOW_URL = os.environ.get("MLFLOW_URL")


def journaliser(rapport, duree):
    """Envoie les metriques d'inference a mlflow (sans bloquer l'analyse)."""
    if not MLFLOW_URL:
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_URL)
        mlflow.set_experiment("cardio-inference")
        with mlflow.start_run(run_name="analyse"):
            mlflow.log_param("prediction", rapport.prediction)
            mlflow.log_metric("probabilite_anormal", rapport.probabilite_anormal)
            mlflow.log_metric("latence_s", duree)
            mlflow.log_metric("nb_sources", len(rapport.sources))
    except Exception:
        print("mlflow indisponible, inference non journalisee")

