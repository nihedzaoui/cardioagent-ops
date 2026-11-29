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
