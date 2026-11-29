import numpy as np
import torch
import torch.nn as nn
import mlflow
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

from donnees import charger_donnees

torch.manual_seed(42)
np.random.seed(42)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("cardio-benchmark")

# donnees : on utilise les spectrogrammes mel
_, _, X_train, X_test, y_train, y_test = charger_donnees()

# normalisation avec la moyenne et l'ecart-type du train seulement
moyenne = X_train.mean()
ecart = X_train.std()
X_train = (X_train - moyenne) / ecart
X_test = (X_test - moyenne) / ecart

# format pytorch : (nb, canaux, hauteur, largeur)
X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test_np = y_test

# poids des classes pour compenser le desequilibre
nb_normal = (y_train == 0).sum().item()
nb_anormal = (y_train == 1).sum().item()
n = len(y_train)
poids = torch.tensor([n / (2 * nb_normal), n / (2 * nb_anormal)],
                     dtype=torch.float32)


# ---------- Modele 3 : CNN custom ----------
class CNNCustom(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 2))

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc(x)


# ---------- Modele 4 : ResNet18 (transfer learning) ----------
def creer_resnet():
    m = resnet18(weights=ResNet18_Weights.DEFAULT)
    # le spectrogramme a 1 canal, pas 3 : on adapte la 1ere couche
    ancienne = m.conv1
    nouvelle = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    nouvelle.weight.data = ancienne.weight.data.sum(dim=1, keepdim=True)
    m.conv1 = nouvelle
    m.fc = nn.Linear(512, 2)
    return m


# ---------- Modele 5 : Transformer-CNN ----------
class TransformerCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # le CNN extrait des motifs locaux
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # apres le CNN : 32 canaux x 16 frequences, 39 pas de temps
        self.proj = nn.Linear(32 * 16, 64)
        self.position = nn.Parameter(torch.zeros(1, 39, 64))
        couche = nn.TransformerEncoderLayer(d_model=64, nhead=4,
                                            dim_feedforward=128,
                                            dropout=0.1, batch_first=True)
        # le Transformer regarde la structure dans le temps (B1, B2)
        self.transformer = nn.TransformerEncoder(couche, num_layers=2)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.cnn(x)                      # (B, 32, 16, 39)
        x = x.permute(0, 3, 1, 2)            # (B, 39, 32, 16)
        x = x.flatten(2)                     # (B, 39, 512)
        x = self.proj(x) + self.position     # (B, 39, 64)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.fc(x)


def entrainer(nom, modele, epochs, lr):
    perte = nn.CrossEntropyLoss(weight=poids)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr)
    taille_batch = 32

    with mlflow.start_run(run_name=nom):
        mlflow.log_params({"epochs": epochs, "lr": lr,
                           "batch_size": taille_batch,
                           "class_weight": "balanced"})

        for ep in range(epochs):
            modele.train()
            ordre = torch.randperm(n)
            total = 0
            for i in range(0, n, taille_batch):
                idx = ordre[i:i + taille_batch]
                optimiseur.zero_grad()
                sortie = modele(X_train[idx])
                l = perte(sortie, y_train[idx])
                l.backward()
                optimiseur.step()
                total += l.item() * len(idx)
            mlflow.log_metric("train_loss", total / n, step=ep)
            print(nom, "epoch", ep + 1, "/", epochs,
                  "| loss :", round(total / n, 4))

        # evaluation sur le test
        modele.eval()
        with torch.no_grad():
            y_pred = modele(X_test).argmax(dim=1).numpy()

        acc = accuracy_score(y_test_np, y_pred)
        prec = precision_score(y_test_np, y_pred)
        rec = recall_score(y_test_np, y_pred)
        f1 = f1_score(y_test_np, y_pred)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1", f1)

        # sauvegarde des poids
        torch.save(modele.state_dict(), "audio_engine/" + nom + ".pt")
        mlflow.log_artifact("audio_engine/" + nom + ".pt")

        print(nom)
        print("  accuracy :", round(acc, 3), "| recall :", round(rec, 3),
              "| f1 :", round(f1, 3))
        print("  matrice de confusion :")
        print(confusion_matrix(y_test_np, y_pred))


entrainer("cnn_custom", CNNCustom(), epochs=20, lr=1e-3)
entrainer("resnet18_transfer", creer_resnet(), epochs=10, lr=1e-4)
entrainer("transformer_cnn", TransformerCNN(), epochs=20, lr=5e-4)
