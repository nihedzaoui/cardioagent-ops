import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator

# motifs de donnees personnelles qui ne doivent jamais sortir
MOTIFS_INTERDITS = [
    r"[\w.+-]+@[\w-]+\.[\w.]+",          # adresse e-mail
    r"(?:\+?\d[\s.-]?){8,}",             # numero de telephone
    r"[A-Za-z]:\\[^\s]+",                # chemin de fichier local
    r"/tmp/[^\s]+",                      # fichier temporaire du serveur
]


def contient_donnee_sensible(texte):
    return any(re.search(m, texte) for m in MOTIFS_INTERDITS)


class RapportCardio(BaseModel):
    prediction: Literal["normal", "anormal"]
    probabilite_anormal: float = Field(ge=0, le=1)
    sources: list[str]
    analyse: str = Field(min_length=10, max_length=2000)
    avertissement: str

    @field_validator("analyse", "avertissement")
    @classmethod
    def pas_de_fuite(cls, valeur):
        if contient_donnee_sensible(valeur):
            raise ValueError("donnee sensible detectee dans la sortie")
        return valeur
