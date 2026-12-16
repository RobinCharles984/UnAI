from model import model, tokenizer
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template # <-- Importante para o formato System/User/Assistant
import torch
import os

print("📥 Carregando o Dataset de Ações da Unity (JSONL)...")
dataset = load_dataset("json", data_files="charles_dataset.jsonl", split="train")

# ==============================================================================
# A MÁGICA DO CHATML: Transformando a conversa no formato nativo do Qwen
# ==============================================================================
print("🗣️ Aplicando o Chat Template (ChatML) do Qwen...")

# Força o tokenizer a usar o formato ChatML (padrão do Qwen)
tokenizer = get_chat_template(
    tokenizer,
    chat_template="chatml",
)

# Função que varre as 800 linhas e formata as tags <|im_start|>system...
def formatting_prompts_func(examples):
    convos = examples["messages"]
    texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False) for convo in convos]
    return { "text" : texts }

dataset = dataset.map(formatting_prompts_func, batched = True)

# ==============================================================================

print("🔌 Conectando o Adaptador LoRA focado em Tool Calling / JSON...")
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

print("🚀 Iniciando Treinamento Intenso para a RTX 5060 Ti...")

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048, # O contexto das ações não é gigante, 2048 sobra espaço e poupa VRAM
    dataset_num_proc = 4,
    args = TrainingArguments(
        output_dir = "agent_charles_cerebro_unity", # Salvando em uma pasta nova!
        per_device_train_batch_size = 4, # <-- AUMENTADO: A RTX 5060 Ti aguenta e acelera o treino
        gradient_accumulation_steps = 4,
        num_train_epochs = 4,            # <-- AUMENTADO: 4 passadas para fixar a estrutura JSON perfeitamente
        learning_rate = 3e-5,            # <-- Levemente maior (3e-5) ideal para Instruction Tuning
        fp16 = False,
        bf16 = True,                     # Acelerador da série RTX 40/50
        logging_steps = 10,
        save_strategy = "no",
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "cosine",
        seed = 3407,
    )
)

# Roda o treinamento
trainer.train()

print("💾 Salvando o LoRA ('Cérebro Unity - Agent Charles')...")
model.save_pretrained("agent_charles_cerebro_unity")
tokenizer.save_pretrained("agent_charles_cerebro_unity")

print("✅ Treinamento concluído com sucesso! Arquivos na pasta 'agent_charles_cerebro_unity'")