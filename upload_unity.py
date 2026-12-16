from unsloth import FastLanguageModel
import torch

print("Carregando o modelo para Merge...")
# Carrega o modelo base e já aplica o LoRA da Unity por cima
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "agent_charles_cerebro_unity", 
    max_seq_length = 2048,
    dtype = torch.bfloat16,
    load_in_4bit = False, # Para o merge perfeito, carregamos em 16-bit
)

HF_TOKEN = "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"
NOME_REPOSITORIO = "Charlinhor/UnAI" 

print("Iniciando Fusão e Upload para o Hugging Face (Privado)...")
# O Unsloth funde os pesos e sobe diretamente para o Hub
model.push_to_hub_merged(
    NOME_REPOSITORIO, 
    tokenizer, 
    save_method = "merged_16bit", 
    token = HF_TOKEN,
    private = True # CRUCIAL: Mantém seu modelo comercial fechado
)
print("Upload concluído!")