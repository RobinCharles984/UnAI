from model import model, tokenizer
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import torch

print("📥 Carregando o Dataset de Correções Validadas...")
# NOTA: Antes de rodar isso, certifique-se de que a Fetin gerou um dataset final
# onde a "correcao_humana_codigo" substituiu a resposta do assistente (nós faremos esse filtro juntos depois).
dataset = load_dataset("json", data_files="seu_dataset_final_validado.jsonl", split="train")

print("🚀 Iniciando Treinamento Pesado para a RTX...")

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 4096,
    dataset_num_proc = 4, # Usa múltiplos núcleos do CPU
    args = TrainingArguments(
        output_dir = "agent_charles_checkpoints",
        per_device_train_batch_size = 4,   # Mais pesado, exige mais VRAM
        gradient_accumulation_steps = 4,   # Multiplicador de lote virtual
        num_train_epochs = 3,              # Lê o dataset inteiro 3 vezes
        learning_rate = 2e-4,
        fp16 = False,
        bf16 = True,                       # Aceleração nativa da série RTX 4000/5000
        logging_steps = 5,
        optim = "adamw_8bit",              # Otimizador de memória
        weight_decay = 0.01,
        seed = 3407,
    ),
)

trainer.train()

print("💾 Salvando o Cérebro Atualizado do Agent Charles...")
# ISSO garante que a pasta de pesos será criada no final, ao contrário do Colab anterior
model.save_pretrained("agent_charles_final_model")
tokenizer.save_pretrained("agent_charles_final_model")
print("✅ Treinamento Concluído com Sucesso e Modelo Salvo!")