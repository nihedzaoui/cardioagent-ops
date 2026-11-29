import os
import sys
from typing import TypedDict
import httpx
from langgraph.graph import StateGraph, END

from agents.schemas import RapportCardio
from rag_engine.recherche import chercher

AUDIO_URL = os.environ.get("AUDIO_ENGINE_URL")
LLM_URL = os.environ.get("LLM_URL")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b-instruct")

AVERTISSEMENT = "Aide a la decision uniquement, ne remplace pas un avis medical."


class Etat(TypedDict, total=False):
    chemin_wav: str
    prediction: str
    probabilite: float
    passages: list
    analyse: str


# agent 1 : analyse du signal audio
def audio_agent(etat):
    if AUDIO_URL:
        with open(etat["chemin_wav"], "rb") as f:
            r = httpx.post(AUDIO_URL + "/predict",
                           files={"fichier": ("audio.wav", f, "audio/wav")}, timeout=60)
        r.raise_for_status()
        res = r.json()
    else:
        sys.path.append(os.path.join(os.path.dirname(__file__), "..", "audio_engine"))
        from inference import predire
        res = predire(etat["chemin_wav"])
    return {"prediction": res["prediction"], "probabilite": res["probabilite_anormal"]}


# agent 2 : recherche dans les recommandations
def rag_agent(etat):
    question = "souffle cardiaque valvulopathie echocardiographie"
    if etat["prediction"] == "anormal":
        question += " signes d'alerte consultation cardiologique"
    return {"passages": chercher(question, k=3)}


# agent 3 : raisonnement avec le LLM (reponse de secours si pas de LLM)
def llm_agent(etat):
    contexte = "\n".join("- " + p["texte"] for p in etat["passages"])
    prompt = ("Tu es un assistant de cardiologie. Le modele audio predit : "
              + etat["prediction"] + " (probabilite " + str(etat["probabilite"]) + ").\n"
              "Appuie-toi uniquement sur ces recommandations :\n" + contexte +
              "\nDonne une courte synthese prudente en francais.")
    if LLM_URL:
        try:
            r = httpx.post(LLM_URL + "/api/generate",
                           json={"model": LLM_MODEL, "prompt": prompt, "stream": False},
                           timeout=120)
            r.raise_for_status()
            return {"analyse": r.json()["response"]}
        except Exception:
            pass
    texte = ("Le signal est classe " + etat["prediction"] + " (probabilite "
             + str(etat["probabilite"]) + "). Recommandations pertinentes : "
             + " ".join(p["texte"] for p in etat["passages"][:2]))
    return {"analyse": texte}


graphe = StateGraph(Etat)
graphe.add_node("audio_agent", audio_agent)
graphe.add_node("rag_agent", rag_agent)
graphe.add_node("llm_agent", llm_agent)
graphe.set_entry_point("audio_agent")
graphe.add_edge("audio_agent", "rag_agent")
graphe.add_edge("rag_agent", "llm_agent")
graphe.add_edge("llm_agent", END)
app = graphe.compile()


def analyser(chemin_wav):
    etat = app.invoke({"chemin_wav": chemin_wav})
    # pydantic verifie la structure de sortie (guardrail)
    return RapportCardio(
        prediction=etat["prediction"],
        probabilite_anormal=etat["probabilite"],
        sources=[p["source"] for p in etat["passages"]],
        analyse=etat["analyse"],
        avertissement=AVERTISSEMENT,
    )
