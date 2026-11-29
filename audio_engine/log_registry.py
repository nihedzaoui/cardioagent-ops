import json
import mlflow
import mlflow.onnx
import onnx

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 1. perte du fine-tuning qlora (rejouee depuis colab)
mlflow.set_experiment("cardio-llm-finetuning")
with mlflow.start_run(run_name="qlora_qwen2.5_7b"):
    mlflow.log_params({"modele": "Qwen2.5-7B-Instruct 4bit", "methode": "QLoRA",
                       "rang": 16, "epochs": 3, "lr": 2e-4,
                       "exemples": 102, "gpu": "Tesla T4"})
    with open("llm_finetuning/loss.json") as f:
        historique = json.load(f)
    for h in historique:
        mlflow.log_metric("train_loss", float(h["loss"]), step=int(h["step"]))
    mlflow.log_artifact("llm_finetuning/courbe_loss.png")
    mlflow.log_artifact("llm_finetuning/loss.json")

# 2. model registry : modele audio retenu
mlflow.set_experiment("cardio-benchmark")
with mlflow.start_run(run_name="registre_cardio_model"):
    mlflow.log_param("modele", "cnn_custom")
    mlflow.log_metric("recall", 0.883)
    mlflow.onnx.log_model(onnx.load("audio_engine/cardio_model.onnx"),
                          name="model", registered_model_name="cardio_model")
print("termine")
