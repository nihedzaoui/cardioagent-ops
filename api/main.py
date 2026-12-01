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


import json
from fastapi.responses import StreamingResponse


@app.post("/analyze_pcg_stream")
async def analyze_pcg_stream(fichier: UploadFile = File(...)):
    """Flux SSE : statut, texte par morceaux, puis rapport complet."""
    if not fichier.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="le fichier doit etre un .wav")
    contenu = await fichier.read()

    def flux():
        yield "event: statut\ndata: " + json.dumps({"etape": "reception"}) + "\n\n"
        if ORCHESTRATOR_URL:
            r = httpx.post(ORCHESTRATOR_URL + "/analyze",
                           files={"fichier": ("audio.wav", contenu, "audio/wav")},
                           timeout=180)
            if r.status_code != 200:
                yield "event: erreur\ndata: " + json.dumps({"detail": "analyse impossible"}) + "\n\n"
                return
            rapport = r.json()
        else:
            rapport = predire_local(contenu)
        yield "event: statut\ndata: " + json.dumps({"etape": "analyse terminee"}) + "\n\n"
        texte = rapport.get("analyse", "")
        for i in range(0, len(texte), 80):
            yield "event: token\ndata: " + json.dumps({"texte": texte[i:i + 80]}) + "\n\n"
        yield "event: rapport\ndata: " + json.dumps(rapport) + "\n\n"

    return StreamingResponse(flux(), media_type="text/event-stream")


from fastapi.responses import JSONResponse


@app.exception_handler(httpx.HTTPError)
async def service_indisponible(request, exc):
    return JSONResponse(status_code=502,
                        content={"detail": "service en aval indisponible"})


from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])


MLFLOW_URL = os.environ.get("MLFLOW_URL", "http://mlflow-server:5000")
MODELES = ["decision_tree", "svm_rbf", "cnn_custom", "resnet18_transfer", "transformer_cnn"]


@app.post("/mel")
async def mel(fichier: UploadFile = File(...)):
    if not AUDIO_URL:
        raise HTTPException(status_code=503, detail="audio-engine non configure")
    contenu = await fichier.read()
    r = httpx.post(AUDIO_URL + "/mel",
                   files={"fichier": ("audio.wav", contenu, "audio/wav")},
                   timeout=60)
    if r.status_code != 200:
        raise HTTPException(status_code=400, detail="fichier audio illisible")
    return r.json()


def metrics_mlflow():
    base = MLFLOW_URL + "/api/2.0/mlflow/"
    exps = httpx.post(base + "experiments/search", json={"max_results": 50},
                      timeout=10).json().get("experiments", [])
    ids = [e["experiment_id"] for e in exps if e["name"] == "cardio-benchmark"]
    if not ids:
        raise HTTPException(status_code=404, detail="experience cardio-benchmark introuvable")
    runs = httpx.post(base + "runs/search",
                      json={"experiment_ids": ids, "max_results": 50},
                      timeout=10).json().get("runs", [])
    resultats = []
    for r in runs:
        nom = r["info"].get("run_name")
        if nom not in MODELES:
            continue
        m = {x["key"]: round(x["value"], 3) for x in r["data"].get("metrics", [])}
        resultats.append({"modele": nom, "run_id": r["info"]["run_id"],
                          "accuracy": m.get("accuracy"), "precision": m.get("precision"),
                          "recall": m.get("recall"), "f1": m.get("f1")})
    if not resultats:
        raise HTTPException(status_code=404, detail="aucun run de modele dans MLflow")
    meilleur = max(resultats, key=lambda x: x["recall"] or 0)
    return {"meilleur_modele": meilleur["modele"], "runs": resultats}


@app.get("/metrics")
def metrics():
    # MLflow d'abord, sinon le fichier versionne (clone propre)
    try:
        return metrics_mlflow()
    except Exception:
        import json
        chemin = os.path.join(os.path.dirname(__file__), "metrics_benchmark.json")
        with open(chemin, encoding="utf-8") as f:
            return json.load(f)
