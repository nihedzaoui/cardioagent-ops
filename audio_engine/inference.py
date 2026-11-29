import os
import json
import numpy as np
import onnxruntime as ort

from preparation import charger_audio, melspectrogramme

DOSSIER = os.path.dirname(os.path.abspath(__file__))

session = ort.InferenceSession(os.path.join(DOSSIER, "cardio_model.onnx"))
with open(os.path.join(DOSSIER, "normalisation.json")) as f:
    norm = json.load(f)


def predire(chemin_wav):
    signal = charger_audio(chemin_wav)
    mel = melspectrogramme(signal)
    # meme normalisation qu'a l'entrainement
    mel = (mel - norm["moyenne"]) / norm["ecart"]
    entree = mel.astype(np.float32)[None, None, :, :]

    sortie = session.run(None, {"spectrogramme": entree})[0][0]
    # softmax pour avoir des probabilites
    e = np.exp(sortie - sortie.max())
    proba = e / e.sum()

    return {
        "prediction": "anormal" if proba[1] > 0.5 else "normal",
        "probabilite_anormal": round(float(proba[1]), 4),
    }
