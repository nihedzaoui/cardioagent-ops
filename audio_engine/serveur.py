import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException

from inference import predire

app = FastAPI(title="audio-engine")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(fichier: UploadFile = File(...)):
    contenu = await fichier.read()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(contenu)
        chemin = tmp.name
    try:
        return predire(chemin)
    except Exception:
        raise HTTPException(status_code=400, detail="fichier audio illisible")
    finally:
        os.remove(chemin)


from preparation import charger_audio, melspectrogramme


@app.post("/mel")
async def mel(fichier: UploadFile = File(...)):
    contenu = await fichier.read()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(contenu)
        chemin = tmp.name
    try:
        signal = charger_audio(chemin)
        m = melspectrogramme(signal)
        return {"mel": [[round(float(v), 1) for v in ligne] for ligne in m]}
    except Exception:
        raise HTTPException(status_code=400, detail="fichier audio illisible")
    finally:
        os.remove(chemin)
