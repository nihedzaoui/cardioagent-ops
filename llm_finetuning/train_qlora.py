import os
import json
os.environ["MLFLOW_EXPERIMENT_NAME"] = "cardio-llm-finetuning"

from unsloth import FastLanguageModel, is_bfloat16_supported
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELE = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"   # qwen 2.5 7b en 4 bits
LONGUEUR = 1024

# 1. chargement du modele quantifie 4 bits
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODELE, max_seq_length=LONGUEUR, load_in_4bit=True)

# 2. adaptateurs LoRA
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)

# 3. dataset
dataset = load_dataset("json", data_files="llm_finetuning/dataset_cardio.jsonl",
                       split="train")


def formater(exemple):
    texte = tokenizer.apply_chat_template(
        exemple["messages"], tokenize=False, add_generation_prompt=False)
    return {"text": texte}


dataset = dataset.map(formater)

# 4. entrainement (la perte est envoyee a mlflow avec report_to)
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text", max_seq_length=LONGUEUR,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        num_train_epochs=3, learning_rate=2e-4,
        fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
        optim="adamw_8bit", logging_steps=1, seed=42,
        output_dir="llm_finetuning/sortie", report_to="mlflow"),
)
trainer.train()

# 5. courbe de perte pour le rapport
historique = [h for h in trainer.state.log_history if "loss" in h]
with open("llm_finetuning/loss.json", "w") as f:
    json.dump(historique, f)
plt.plot([h["step"] for h in historique], [h["loss"] for h in historique])
plt.xlabel("etape")
plt.ylabel("perte d'entrainement")
plt.title("QLoRA Qwen2.5-7B : perte")
plt.savefig("llm_finetuning/courbe_loss.png")

# 6. sauvegarde de l'adaptateur et export gguf (q4_k_m) pour ollama
model.save_pretrained("llm_finetuning/adaptateur_lora")
tokenizer.save_pretrained("llm_finetuning/adaptateur_lora")
model.save_pretrained_gguf("llm_finetuning/gguf", tokenizer,
                           quantization_method="q4_k_m")
print("termine")
