import os
import glob
import numpy as np
import pandas as pd
import librosa

SR = 2000          # frequence demandee dans le sujet
DUREE = 5          # secondes
TAILLE = SR * DUREE


def charger_audio(chemin):
    # chargement + reechantillonnage a 2000 Hz
    signal, _ = librosa.load(chemin, sr=SR)
    # normalisation de l'amplitude
    signal = signal / (np.max(np.abs(signal)) + 1e-8)
    # on force la duree a 5 secondes
    if len(signal) < TAILLE:
        signal = np.pad(signal, (0, TAILLE - len(signal)))
    else:
        signal = signal[:TAILLE]
    return signal


def liste_physionet(dossier):
    fichiers = []
    for d in sorted(glob.glob(os.path.join(dossier, "training-*"))):
        ref = pd.read_csv(os.path.join(d, "REFERENCE.csv"), header=None)
        for nom, label in zip(ref[0], ref[1]):
            chemin = os.path.join(d, nom + ".wav")
            # dans physionet : -1 = normal, 1 = anormal
            y = 0 if label == -1 else 1
            fichiers.append((chemin, y, "physionet"))
    return fichiers


def liste_pascal(dossier):
    fichiers = []
    for chemin in glob.glob(os.path.join(dossier, "set_*", "*.wav")):
        nom = os.path.basename(chemin).lower()
        if "normal" in nom:
            fichiers.append((chemin, 0, "pascal"))
        elif "murmur" in nom or "extrahls" in nom:
            fichiers.append((chemin, 1, "pascal"))
        # artifact et extrastole : on ignore
    return fichiers


def extraire_features(signal):
    mfcc = librosa.feature.mfcc(y=signal, sr=SR, n_mfcc=13)
    zcr = librosa.feature.zero_crossing_rate(signal)
    # vecteur 1D : moyenne et ecart-type de chaque coefficient
    return np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        [zcr.mean(), zcr.std()]
    ])


def melspectrogramme(signal):
    mel = librosa.feature.melspectrogram(y=signal, sr=SR, n_mels=64, hop_length=64)
    return librosa.power_to_db(mel, ref=np.max)


if __name__ == "__main__":
    fichiers = liste_physionet("data/physionet") + liste_pascal("data/pascal")
    print("nombre de fichiers :", len(fichiers))

    X_feat, X_mel, y, source = [], [], [], []
    for chemin, label, src in fichiers:
        try:
            sig = charger_audio(chemin)
        except Exception as e:
            print("erreur sur", chemin, e)
            continue
        X_feat.append(extraire_features(sig))
        X_mel.append(melspectrogramme(sig))
        y.append(label)
        source.append(src)

    X_feat = np.array(X_feat)
    X_mel = np.array(X_mel)
    y = np.array(y)

    os.makedirs("data/processed", exist_ok=True)
    np.save("data/processed/X_feat.npy", X_feat)
    np.save("data/processed/X_mel.npy", X_mel)
    np.save("data/processed/y.npy", y)
    pd.Series(source).to_csv("data/processed/source.csv", index=False)

    print("features :", X_feat.shape, "| mel :", X_mel.shape)
    print("normal / anormal :", np.bincount(y))