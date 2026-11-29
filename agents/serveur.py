import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException

from agents.graphe import analyser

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
        return analyser(chemin).model_dump()
    except Exception:
        raise HTTPException(status_code=400, detail="analyse impossible")
    finally:
        os.remove(chemin)
