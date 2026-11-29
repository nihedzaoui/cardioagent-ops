import numpy as np
import soundfile as sf

from preparation import (charger_audio, extraire_features,
                         melspectrogramme, SR, TAILLE)


def creer_wav(chemin, duree, sr=4000):
    t = np.linspace(0, duree, int(sr * duree))
    signal = 0.5 * np.sin(2 * np.pi * 50 * t)
    sf.write(str(chemin), signal, sr)


def test_duree_fixe_audio_court(tmp_path):
    chemin = tmp_path / "court.wav"
    creer_wav(chemin, 2)
    signal = charger_audio(str(chemin))
    assert len(signal) == TAILLE


def test_duree_fixe_audio_long(tmp_path):
    chemin = tmp_path / "long.wav"
    creer_wav(chemin, 9)
    signal = charger_audio(str(chemin))
    assert len(signal) == TAILLE


def test_normalisation_amplitude(tmp_path):
    chemin = tmp_path / "a.wav"
    creer_wav(chemin, 5)
    signal = charger_audio(str(chemin))
    assert np.max(np.abs(signal)) <= 1.0


def test_features_shape():
    signal = np.random.randn(TAILLE)
    assert extraire_features(signal).shape == (28,)


def test_melspectrogramme_shape():
    signal = np.random.randn(TAILLE)
    assert melspectrogramme(signal).shape == (64, 157)

import pandas as pd
from preparation import liste_physionet, liste_pascal


def test_liste_physionet(tmp_path):
    dossier = tmp_path / "training-a"
    dossier.mkdir()
    ref = pd.DataFrame([["a0001", -1], ["a0002", 1]])
    ref.to_csv(dossier / "REFERENCE.csv", header=False, index=False)
    fichiers = liste_physionet(str(tmp_path))
    assert len(fichiers) == 2
    assert fichiers[0][1] == 0
    assert fichiers[1][1] == 1


def test_liste_pascal(tmp_path):
    dossier = tmp_path / "set_a"
    dossier.mkdir()
    for nom in ["normal__1.wav", "murmur__2.wav", "artifact__3.wav"]:
        (dossier / nom).write_bytes(b"")
    fichiers = liste_pascal(str(tmp_path))
    # artifact est ignore
    assert len(fichiers) == 2
