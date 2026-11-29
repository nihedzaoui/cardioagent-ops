import os
import sys
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

# pour retrouver inference.py dans audio_engine
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "audio_engine"))
from inference import predire

app = FastAPI(title="CardioAgent-Ops API Gateway")


class Resultat(BaseModel):
    prediction: str
    probabilite_anormal: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze_pcg", response_model=Resultat)
async def analyze_pcg(fichier: UploadFile = File(...)):
    if not fichier.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="le fichier doit etre un .wav")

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
