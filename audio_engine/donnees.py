import numpy as np
from sklearn.model_selection import train_test_split


def charger_donnees():
    X_feat = np.load("data/processed/X_feat.npy")
    X_mel = np.load("data/processed/X_mel.npy")
    y = np.load("data/processed/y.npy")

    # meme decoupage pour tous les modeles (random_state fixe)
    indices = np.arange(len(y))
    i_train, i_test = train_test_split(
        indices, test_size=0.2, stratify=y, random_state=42
    )
    return (X_feat[i_train], X_feat[i_test],
            X_mel[i_train], X_mel[i_test],
            y[i_train], y[i_test])