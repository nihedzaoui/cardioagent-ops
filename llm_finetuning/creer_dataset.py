import json
import random

random.seed(42)

SYSTEM = ("Tu es un assistant de cardiologie. Tu aides a interpreter le resultat "
          "d'un modele d'analyse de phonocardiogramme. Tu restes prudent et tu "
          "rappelles que tu ne remplaces pas un medecin.")

# questions de base
base = [
    ("Que sont les bruits B1 et B2 ?",
     "B1 et B2 correspondent a la fermeture des valves cardiaques. B1 marque le debut de la systole et B2 sa fin. Un souffle systolique se place entre B1 et B2, un souffle diastolique apres B2."),
    ("Un souffle cardiaque est-il toujours grave ?",
     "Non. Un souffle peut etre innocent ou lie a une valvulopathie. Devant un souffle suspect, l'echocardiographie transthoracique est l'examen de reference pour preciser la cause."),
    ("Quels symptomes doivent faire consulter rapidement en presence d'un souffle ?",
     "Une syncope, une douleur thoracique a l'effort ou une dyspnee d'apparition recente associees a un souffle imposent une consultation cardiologique rapide."),
    ("Comment evalue-t-on une insuffisance mitrale ?",
     "Par echocardiographie. La surveillance depend de la severite, des symptomes et de la fonction du ventricule gauche."),
    ("Que faire chez un patient asymptomatique avec un souffle sans signe de gravite ?",
     "Une surveillance clinique et echographique reguliere est recommandee, avec reevaluation en cas d'apparition de symptomes."),
    ("Quels sont les symptomes d'une stenose aortique severe ?",
     "Les symptomes classiques sont la dyspnee, l'angor et la syncope. Une stenose aortique severe symptomatique justifie une evaluation rapide par l'equipe cardiaque."),
    ("Un phonocardiogramme classe normal exclut-il une maladie cardiaque ?",
     "Non. Le resultat d'un modele automatique est une aide et peut se tromper. Si des symptomes existent, un avis medical reste necessaire."),
    ("Quelle est la difference entre un souffle systolique et diastolique ?",
     "Le souffle systolique se situe entre B1 et B2, le souffle diastolique apres B2. Leur localisation oriente vers differentes valvulopathies."),
    ("Pourquoi utilise-t-on l'echocardiographie devant un souffle suspect ?",
     "Parce qu'elle permet de visualiser les valves et de mesurer la severite d'une valvulopathie, ce que l'ecoute seule ne permet pas."),
    ("Peux-tu poser un diagnostic a partir d'un enregistrement ?",
     "Non. Je peux aider a interpreter le resultat d'un modele, mais seul un medecin peut poser un diagnostic apres examen clinique."),
    ("Que signifie une probabilite d'anomalie de 0.5 ?",
     "Le modele est indecis. Ce resultat doit etre interprete avec prudence et confirme par un examen clinique."),
    ("Que doit-on faire si l'enregistrement est de mauvaise qualite ?",
     "Refaire l'enregistrement dans un environnement calme, car le bruit ambiant peut fausser l'analyse automatique."),
]

exemples = [{"messages": [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": q},
    {"role": "assistant", "content": a}]} for q, a in base]

# cas : resultat du modele audio
for _ in range(45):
    p = round(random.uniform(0.60, 0.99), 2)
    q = ("Le modele audio predit anormal avec une probabilite de " + str(p) +
         ". Que recommandes-tu ?")
    a = ("Le signal est classe anormal (probabilite " + str(p) + "). Cela suggere un souffle ou une anomalie, "
         "sans permettre de conclure. Une consultation cardiologique avec echocardiographie transthoracique est recommandee. "
         "Si une syncope, une douleur thoracique a l'effort ou une dyspnee recente existent, la consultation doit etre rapide. "
         "Ceci est une aide a la decision et ne remplace pas un avis medical.")
    exemples.append({"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": q},
        {"role": "assistant", "content": a}]})

for _ in range(45):
    p = round(random.uniform(0.01, 0.40), 2)
    q = ("Le modele audio predit normal, probabilite d'anomalie " + str(p) +
         ". Que dois-je retenir ?")
    a = ("Le signal est classe normal (probabilite d'anomalie " + str(p) + "). Ce resultat est rassurant mais n'exclut pas une maladie. "
         "En presence de symptomes, un avis medical reste necessaire. Sans signe de gravite, une surveillance clinique reguliere suffit. "
         "Ceci est une aide a la decision et ne remplace pas un avis medical.")
    exemples.append({"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": q},
        {"role": "assistant", "content": a}]})

random.shuffle(exemples)
with open("llm_finetuning/dataset_cardio.jsonl", "w", encoding="utf-8") as f:
    for e in exemples:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
print(len(exemples), "exemples")
