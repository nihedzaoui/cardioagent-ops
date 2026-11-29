import os
import sys
import tempfile
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

# si AUDIO_ENGINE_URL existe (docker), on appelle le service audio-engine
# sinon on utilise le modele directement (tests, usage local)
AUDIO_URL = os.environ.get("AUDIO_ENGINE_URL")

if not AUDIO_URL:
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "audio_engine"))
    from inference import predire

app = FastAPI(title="CardioAgent-Ops API Gateway")


class Resultat(BaseModel):
    prediction: str
    probabilite_anormal: float


def predire_distant(contenu):
    r = httpx.post(AUDIO_URL + "/predict",
                   files={"fichier": ("audio.wav", contenu, "audio/wav")},
                   timeout=60)
    if r.status_code != 200:
        raise HTTPException(status_code=400, detail="fichier audio illisible")
    return r.json()


def predire_local(contenu):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(contenu)
        chemin = tmp.name
    try:
        return predire(chemin)
    except Exception:
        raise HTTPException(status_code=400, detail="fichier audio illisible")
    finally:
        os.remove(chemin)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze_pcg", response_model=Resultat)
async def analyze_pcg(fichier: UploadFile = File(...)):
    if not fichier.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="le fichier doit etre un .wav")
    contenu = await fichier.read()
    if AUDIO_URL:
        return predire_distant(contenu)
    return predire_local(contenu)


ORCHESTRATOR_URL = os.environ.get("ORCHESTRATOR_URL")


@app.post("/analyze_report")
async def analyze_report(fichier: UploadFile = File(...)):
    if not ORCHESTRATOR_URL:
        raise HTTPException(status_code=503, detail="orchestrateur non configure")
    contenu = await fichier.read()
    r = httpx.post(ORCHESTRATOR_URL + "/analyze",
                   files={"fichier": ("audio.wav", contenu, "audio/wav")},
                   timeout=180)
    if r.status_code != 200:
        raise HTTPException(status_code=400, detail="analyse impossible")
    return r.json()
