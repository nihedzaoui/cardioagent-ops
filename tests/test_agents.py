import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from agents.schemas import RapportCardio
from agents.graphe import analyser
from rag_engine.recherche import chercher


def test_schema_valide():
    r = RapportCardio(prediction="normal", probabilite_anormal=0.2,
                      sources=["a"], analyse="une analyse assez longue",
                      avertissement="x")
    assert r.prediction == "normal"


def test_schema_refuse_probabilite():
    with pytest.raises(ValidationError):
        RapportCardio(prediction="normal", probabilite_anormal=1.5,
                      sources=[], analyse="une analyse assez longue",
                      avertissement="x")


def test_schema_refuse_prediction():
    with pytest.raises(ValidationError):
        RapportCardio(prediction="peut-etre", probabilite_anormal=0.5,
                      sources=[], analyse="une analyse assez longue",
                      avertissement="x")


def test_rag_trouve_stenose():
    res = chercher("stenose aortique remplacement valvulaire", k=1)
    assert "stenose aortique" in res[0]["source"]


def test_graphe_complet(tmp_path):
    chemin = tmp_path / "t.wav"
    t = np.linspace(0, 5, 20000)
    sf.write(str(chemin), 0.5 * np.sin(2 * np.pi * 40 * t), 4000)
    rapport = analyser(str(chemin))
    assert rapport.prediction in ["normal", "anormal"]
    assert len(rapport.sources) == 3


def test_refuse_email():
    with pytest.raises(ValidationError):
        RapportCardio(prediction="normal", probabilite_anormal=0.2,
                      sources=[], analyse="contactez jean@mail.com pour le dossier",
                      avertissement="x")


def test_refuse_chemin_local():
    with pytest.raises(ValidationError):
        RapportCardio(prediction="normal", probabilite_anormal=0.2,
                      sources=[], analyse="fichier lu dans /tmp/abc123.wav",
                      avertissement="x")


def test_refuse_analyse_trop_longue():
    with pytest.raises(ValidationError):
        RapportCardio(prediction="normal", probabilite_anormal=0.2,
                      sources=[], analyse="a" * 2500, avertissement="x")
