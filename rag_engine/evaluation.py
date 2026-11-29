from rag_engine.recherche import chercher

# (question, source attendue)
CAS = [
    ("Quel examen pour evaluer un souffle suspect ?", "evaluation d'un souffle"),
    ("Quels symptomes dans la stenose aortique severe ?", "stenose aortique"),
    ("Comment surveiller une insuffisance mitrale ?", "insuffisance mitrale"),
    ("Que faire pour un patient sans symptome avec un souffle ?", "asymptomatique"),
    ("A quoi correspondent B1 et B2 ?", "auscultation"),
    ("Syncope et douleur thoracique avec un souffle ?", "signes d'alerte"),
    ("Remplacement valvulaire et equipe cardiaque", "stenose aortique"),
    ("Echocardiographie transthoracique examen de reference", "evaluation d'un souffle"),
]

top1 = top3 = 0
for question, attendu in CAS:
    res = chercher(question, k=3)
    sources = [r["source"] for r in res]
    ok1 = attendu in sources[0]
    ok3 = any(attendu in s for s in sources)
    top1 += ok1
    top3 += ok3
    print("OK " if ok1 else ("~3 " if ok3 else "KO "), question, "->", sources[0])

n = len(CAS)
print("recall@1 :", round(top1 / n, 2), "| recall@3 :", round(top3 / n, 2))
