import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def creer_wav(chemin):
    t = np.linspace(0, 5, 20000)
    sf.write(str(chemin), 0.5 * np.sin(2 * np.pi * 40 * t), 4000)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_analyze_pcg_ok(tmp_path):
    chemin = tmp_path / "test.wav"
    creer_wav(chemin)
    with open(chemin, "rb") as f:
        r = client.post("/analyze_pcg", files={"fichier": ("test.wav", f, "audio/wav")})
    assert r.status_code == 200
    data = r.json()
    assert data["prediction"] in ["normal", "anormal"]
    assert 0 <= data["probabilite_anormal"] <= 1


def test_mauvaise_extension():
    r = client.post("/analyze_pcg", files={"fichier": ("test.txt", b"abc", "text/plain")})
    assert r.status_code == 400


def test_wav_corrompu():
    r = client.post("/analyze_pcg", files={"fichier": ("faux.wav", b"pas de l'audio", "audio/wav")})
    assert r.status_code == 400


def test_stream_sse(tmp_path):
    chemin = tmp_path / "s.wav"
    creer_wav(chemin)
    with open(chemin, "rb") as f:
        r = client.post("/analyze_pcg_stream", files={"fichier": ("s.wav", f, "audio/wav")})
    assert r.status_code == 200
    assert "event: rapport" in r.text
