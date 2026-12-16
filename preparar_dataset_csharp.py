from datasets import load_dataset
import json

print("⏳ Conectando ao Hugging Face e baixando um dataset massivo de códigos (122k exemplos)...")
# Trocamos para um dataset muito maior, público e altamente estável
dataset = load_dataset("TokenBender/code_instructions_122k_alpaca_style", split="train")

print("🔍 Filtrando e extraindo apenas os desafios e lógicas em C#...")
csharp_dataset = []

# System Prompt rigoroso para o Charles se especializar na linguagem
SYSTEM_PROMPT = """Você é o Agent Charles, Desenvolvedor Sênior em C# e Arquitetura de Software.
Diretrizes:
1. Responda em Português do Brasil.
2. Forneça o código C# completo, limpo e otimizado.
3. Não use marcadores de espaço como //... ou omita métodos. Entregue scripts 100% funcionais."""

for item in dataset:
    # Prevenção contra dados nulos
    instruction = str(item.get("instruction", "")).lower()
    output = str(item.get("output", "")).lower()
    
    # Filtra rigorosamente apenas se a palavra c# ou csharp estiver na instrução ou resposta
    if "c#" in instruction or "csharp" in instruction or "c#" in output:
        user_text = str(item.get("instruction", ""))
        
        # Junta o contexto (input) se existir no dataset
        if item.get("input") and str(item["input"]).strip() != "":
            user_text += f"\nContexto: {item['input']}"
            
        assistant_text = str(item.get("output", ""))
        
        # Formata para o padrão ChatML da Qwen
        linha_formatada = {
            "text": f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n<|user|>\n{user_text}<|end|>\n<|assistant|>\n{assistant_text}<|end|>"
        }
        csharp_dataset.append(linha_formatada)

print(f"✅ Encontrados {len(csharp_dataset)} scripts puramente em C# de nível profissional.")

print("💾 Salvando o arquivo dataset_charles_csharp.jsonl...")
with open("dataset_charles_csharp.jsonl", "w", encoding="utf-8") as f:
    for item in csharp_dataset:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("🚀 Dataset pronto! Você pode iniciar o treinamento.")