from fastapi import FastAPI

app = FastAPI(title="agent-orchestrator")


@app.get("/health")
def health():
    return {"status": "ok", "service": "agent-orchestrator"}
