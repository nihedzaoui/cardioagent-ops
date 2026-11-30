# CardioAgent-Ops

Plateforme micro-services pour l'analyse de sons cardiaques (PCG) : audio, MLOps, LLM fine-tuné, RAG et agents LangGraph.

## Lancement

    docker compose up --build

Endpoint principal : POST /analyze_pcg (fichier .wav) sur http://127.0.0.1:8080

## Architecture (6 micro-services, réseau docker-network)

| Service | Rôle |
|---|---|
| llm-server | LLM fine-tuné QLoRA (Ollama, GGUF) |
| vector-db | Qdrant, recommandations ESC |
| audio-engine | Inférence ONNX Runtime + Librosa |
| agent-orchestrator | Graphe LangGraph à 3 agents, guardrails Pydantic |
| api-gateway | FastAPI : /analyze_pcg, /analyze_report, /analyze_pcg_stream (SSE) |
| mlflow-server | Suivi des expériences et registre |

## 1. Données

PhysioNet 2016 + PASCAL, rééchantillonnage 2000 Hz, durée fixée à 5 s, MFCC, ZCR et spectrogrammes Mel.

- 3739 fichiers : 2926 normaux, 813 anormaux (22 % d'anormaux)
- Features 1D : (3739, 28), spectrogrammes Mel : (3739, 64, 157)
- Déséquilibre traité avec class_weight="balanced", après un split stratifié 80/20 (random_state=42)

## 2. Benchmark des 5 algorithmes (MLflow)

Critère de sélection : recall sur la classe pathologique.

| Modèle | Accuracy | Recall | F1 |
|---|---|---|---|
| Decision Tree | 0.805 | 0.724 | 0.618 |
| SVM RBF | 0.845 | 0.847 | 0.704 |
| CNN custom | 0.793 | 0.883 | 0.650 |
| ResNet18 (transfer learning) | 0.862 | 0.706 | 0.691 |
| Transformer-CNN | 0.856 | 0.828 | 0.714 |

Modèle retenu : CNN custom (recall 0.883), exporté en audio_engine/cardio_model.onnx et enregistré dans le registre MLflow.
Compromis : le CNN custom a la plus faible précision (0.514). Il génère plus de fausses alertes, mais rate moins de cas pathologiques, ce qui est préférable en dépistage.


![Runs MLflow](docs/mlflow_runs.png)

## 3. Fine-tuning du LLM (QLoRA)

Dataset d'instructions : llm_finetuning/dataset_cardio.jsonl. Script : train_qlora.py (exécuté sur GPU, Colab/Kaggle).
Courbe de perte : llm_finetuning/courbe_loss.png (valeurs dans loss.json). Le GGUF n'est pas versionné (trop lourd), il est chargé dans Ollama avec le Modelfile.

## 4. RAG

Chunking et embedding des recommandations ESC, indexation dans Qdrant (rag_engine/). Résultats de recherche (k=3) :

**Requête : souffle systolique**

- {'source': "ESC valvulopathies - evaluation d'un souffle", 'texte': "Un souffle cardiaque systolique peut etre innocent ou lie a une valvulopathie. Devant un souffle suspect, l'echocardiographie trans
- {'source': 'ESC - auscultation et bruits cardiaques', 'texte': 'Les bruits B1 et B2 correspondent a la fermeture des valves. Un souffle systolique apparait entre B1 et B2, un souffle diastolique apres
- {'source': 'ESC valvulopathies - patient asymptomatique', 'texte': 'Chez un patient asymptomatique avec un souffle sans signe de gravite, une surveillance clinique et echographique reguliere est recom

**Requête : stenose aortique severe**

- {'source': 'ESC valvulopathies - stenose aortique', 'texte': "Une stenose aortique severe symptomatique justifie une evaluation rapide par l'equipe cardiaque pour un remplacement valvulaire. Les sympt
- {'source': "ESC - signes d'alerte", 'texte': "Une syncope, une douleur thoracique a l'effort ou une dyspnee d'apparition recente associees a un souffle imposent une consultation cardiologique rapide."
- {'source': 'ESC - auscultation et bruits cardiaques', 'texte': 'Les bruits B1 et B2 correspondent a la fermeture des valves. Un souffle systolique apparait entre B1 et B2, un souffle diastolique apres

**Requête : insuffisance cardiaque diagnostic**

- {'source': 'ESC valvulopathies - insuffisance mitrale', 'texte': 'Une insuffisance mitrale est evaluee par echocardiographie. La surveillance depend de la severite, des symptomes et de la fonction du 
- {'source': 'ESC valvulopathies - stenose aortique', 'texte': "Une stenose aortique severe symptomatique justifie une evaluation rapide par l'equipe cardiaque pour un remplacement valvulaire. Les sympt
- {'source': "ESC valvulopathies - evaluation d'un souffle", 'texte': "Un souffle cardiaque systolique peut etre innocent ou lie a une valvulopathie. Devant un souffle suspect, l'echocardiographie trans

**Requête : quand faire une echocardiographie**

- {'source': "ESC - signes d'alerte", 'texte': "Une syncope, une douleur thoracique a l'effort ou une dyspnee d'apparition recente associees a un souffle imposent une consultation cardiologique rapide."
- {'source': 'ESC valvulopathies - insuffisance mitrale', 'texte': 'Une insuffisance mitrale est evaluee par echocardiographie. La surveillance depend de la severite, des symptomes et de la fonction du 
- {'source': "ESC valvulopathies - evaluation d'un souffle", 'texte': "Un souffle cardiaque systolique peut etre innocent ou lie a une valvulopathie. Devant un souffle suspect, l'echocardiographie trans


Le corpus couvre les valvulopathies et l'auscultation : la recherche retrouve les bons passages dans ce périmètre, mais un sujet hors corpus (ex. insuffisance cardiaque) renvoie des passages voisins.

## 5. Tests et couverture

20 tests Pytest réussis, couverture totale 78 % (détail : couverture.txt).
agents/suivi.py (0 %) n'est pas couvert, car il nécessite un serveur MLflow actif.

## 6. Ressources (docker stats, 40 s après le démarrage, CPU)

| Conteneur | Mémoire |
|---|---|
| vector-db | 51 MiB |
| agent-orchestrator | 175 MiB |
| api-gateway | 40 MiB |
| audio-engine | 84 MiB |
| mlflow-server | 1.38 GiB (pic observé : 1.87 GiB) |

Aucun GPU utilisé en local (VRAM : 0). Le LLM 7B (llm-server) n'est pas lancé sur CPU, il nécessite un GPU.

## 7. Limites

Sur CPU, /analyze_report prend environ 48 s : llm-server n'est pas démarré, donc l'appel attend avant que l'orchestrateur se replie sur un texte généré sans LLM.



