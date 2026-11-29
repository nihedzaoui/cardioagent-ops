import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException

import time
from agents.graphe import analyser
from agents.suivi import journaliser

app = FastAPI(title="agent-orchestrator")


@app.get("/health")
def health():
    return {"status": "ok", "service": "agent-orchestrator"}


@app.post("/analyze")
async def analyze(fichier: UploadFile = File(...)):
    contenu = await fichier.read()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(contenu)
        chemin = tmp.name
    try:
        debut = time.time()
        rapport = analyser(chemin)
        journaliser(rapport, time.time() - debut)
        return rapport.model_dump()
    except Exception:
        raise HTTPException(status_code=400, detail="analyse impossible")
    finally:
        os.remove(chemin)

