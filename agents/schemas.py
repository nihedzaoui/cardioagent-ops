from typing import Literal
from pydantic import BaseModel, Field


class RapportCardio(BaseModel):
    prediction: Literal["normal", "anormal"]
    probabilite_anormal: float = Field(ge=0, le=1)
    sources: list[str]
    analyse: str = Field(min_length=10)
    avertissement: str
