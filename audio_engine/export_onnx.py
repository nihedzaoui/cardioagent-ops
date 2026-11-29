import json
import numpy as np
import torch
import mlflow
import onnxruntime as ort
from sklearn.metrics import recall_score, accuracy_score, confusion_matrix

from donnees import charger_donnees
from modeles import CNNCustom

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("cardio-benchmark")

_, _, X_train, X_test, _, y_test = charger_donnees()

# meme normalisation qu'a l'entrainement
moyenne = float(X_train.mean())
ecart = float(X_train.std())
X_test = ((X_test - moyenne) / ecart).astype(np.float32)[:, None, :, :]

# chargement du meilleur modele (meilleur recall)
modele = CNNCustom()
modele.load_state_dict(torch.load("audio_engine/cnn_custom.pt"))
modele.eval()

# export ONNX
exemple = torch.tensor(X_test[:1])
torch.onnx.export(
    modele, exemple, "audio_engine/cardio_model.onnx",
    input_names=["spectrogramme"], output_names=["sortie"],
    dynamic_axes={"spectrogramme": {0: "batch"}, "sortie": {0: "batch"}},
    opset_version=17, dynamo=False,
)

# on garde la normalisation pour l'api
with open("audio_engine/normalisation.json", "w") as f:
    json.dump({"moyenne": moyenne, "ecart": ecart}, f)

# verification avec onnx runtime
session = ort.InferenceSession("audio_engine/cardio_model.onnx")
sortie_onnx = session.run(None, {"spectrogramme": X_test})[0]
with torch.no_grad():
    sortie_torch = modele(torch.tensor(X_test)).numpy()

ecart_max = np.abs(sortie_onnx - sortie_torch).max()
y_pred = sortie_onnx.argmax(axis=1)
acc = accuracy_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)

print("difference max torch / onnx :", ecart_max)
print("accuracy onnx :", round(acc, 3), "| recall onnx :", round(rec, 3))
print(confusion_matrix(y_test, y_pred))

with mlflow.start_run(run_name="export_onnx_cnn_custom"):
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("recall", rec)
    mlflow.log_metric("diff_max_torch_onnx", float(ecart_max))
    mlflow.log_artifact("audio_engine/cardio_model.onnx")
    mlflow.log_artifact("audio_engine/normalisation.json")
