from model import model, tokenizer
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import FastLanguageModel # <-- Importação necessária para o LoRA
import torch
import os

print("📥 Carregando o Dataset de Correções Validadas...")
dataset = load_dataset("json", data_files="dataset_charles_csharp.jsonl", split="train")

print("🔌 Conectando o Adaptador LoRA (Cérebro em Branco) ao modelo base...")
# É ESTE BLOCO AQUI que avisa o sistema que não vamos alterar o modelo base, 
# mas sim treinar um "chip" destacável por cima dele.
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, 
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = False,
    loftq_config = None,
)

print("🚀 Iniciando Treinamento Pesado para a RTX...")

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 4096,
    dataset_num_proc = 4, # Usa múltiplos núcleos do CPU
    args = TrainingArguments(
        output_dir = "agent_charles_cerebro_csharp", # Pasta onde o Cérebro C# será salvo
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        num_train_epochs = 3,            # Lê os códigos reais 3 vezes para fixar a lógica
        learning_rate = 2e-5,            # Taxa bem baixa para não estragar a inteligência original
        fp16 = False,
        bf16 = True,                     # Perfeito para suas RTX 5060 Ti
        logging_steps = 10,
        save_strategy = "no",            # Evita o erro de Pickling no Python 3.13
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "cosine",
        seed = 3407,
    )
)

# Roda o treinamento UMA única vez
trainer.train()

print("💾 Salvando APENAS a camada de inteligência nova (O LoRA / 'Cérebro C#')...")
model.save_pretrained("agent_charles_cerebro_csharp")
tokenizer.save_pretrained("agent_charles_cerebro_csharp")

print("✅ Cérebro C# treinado e salvo com sucesso! Arquivos prontos na pasta 'agent_charles_cerebro_csharp'")