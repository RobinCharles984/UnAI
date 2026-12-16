from unsloth import FastLanguageModel
import torch

HF_TOKEN = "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"

print("Carregando o Cérebro C# para Merge...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "agent_charles_cerebro_csharp", 
    max_seq_length = 4096,
    dtype = torch.bfloat16,
    load_in_4bit = False, 
)

print("Iniciando Fusão e Upload do C# para o Hugging Face (Privado)...")
model.push_to_hub_merged(
    "Charlinhor/UnAI_CSHARP", # Nome diferente!
    tokenizer, 
    save_method = "merged_16bit", 
    token = HF_TOKEN,
    private = True # Garante que o projeto continue fechado e comercial
)
print("Upload do Cérebro C# concluído!")