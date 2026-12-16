from model import model, tokenizer, MODO_ATUAL, carregar_modelo_no_modo
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
import json
from datetime import datetime
import os

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

tokenizer = get_chat_template(tokenizer, chat_template = "qwen-2.5")

def salvar_historico(contexto, prompt_usuario, resposta_ia):
    # SALVAR TXT (Leitura Humana Rápida)
    with open("historico_unity.txt", "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"DATA: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n\n")
        f.write(f"CONTEXTO: {contexto}\n\nUSUÁRIO:\n{prompt_usuario}\n\nASSISTENTE:\n{resposta_ia}\n")

    # SALVAR JSONL (Data Poisoning Proof - Pronto para Correção da Fetin)
    conversa_json = {
        "messages": [
            {"role": "system", "content": f"Você é um assistente especialista em Unity 3D usando C#. Contexto do projeto: {contexto}"},
            {"role": "user", "content": prompt_usuario},
            {"role": "assistant", "content": resposta_ia}
        ],
        "auditoria": {
            "data": datetime.now().isoformat(),
            "status": "pendente", # Pode ser mudado para 'aprovado' ou 'corrigido'
            "correcao_humana_codigo": "", # A Fetin preenche isso com a resposta perfeita
            "notas_da_equipe": ""
        }
    }

    with open("historico_unity_correcoes.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(conversa_json, ensure_ascii=False) + "\n")
    print("Log de auditoria salvo. Pronto para validação da equipe!")

def conversar_com_charles(prompt, contexto_unity=""):
    global model, tokenizer
    tokenizer = get_chat_template(tokenizer, chat_template = "qwen-2.5")
    texto = prompt.strip()

    if texto.startswith("/modo"):
        partes = texto.split()
        if len(partes) > 1 and partes[1].upper() in ["Q4", "NATIVA"]:
            carregar_modelo_no_modo(partes[1].upper())
            return f"Modo alterado para {partes[1].upper()}."

    print(f"\n🧠 Charles (Modo {MODO_ATUAL}) está gerando o código...")
    FastLanguageModel.for_inference(model)

    conversa = [
        {"role": "system", "content": f"Você é um assistente especialista em Unity 3D usando C#. Contexto do projeto: {contexto_unity}"},
        {"role": "user", "content": texto}
    ]

    inputs = tokenizer.apply_chat_template(conversa, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    outputs = model.generate(
        **inputs,
        max_new_tokens = 2048, # Aumentado para não cortar scripts pela metade
        pad_token_id = tokenizer.pad_token_id,
        use_cache = True,
        temperature = 0.2
    )

    tamanho_prompt_entrada = inputs["input_ids"].shape[1]
    resposta_codigo_real = tokenizer.decode(outputs[0][tamanho_prompt_entrada:], skip_special_tokens=True)

    print("\n🤖 Agent Charles:\n" + resposta_codigo_real)
    salvar_historico(contexto_unity, texto, resposta_codigo_real)
    return resposta_codigo_real

# --- Teste de Execução ---
if __name__ == "__main__":
    conversar_com_charles(
        prompt="Gere um script básico para instanciar um Player na posição do Prefab 'Start Point'.",
        contexto_unity="Metacare Land - Jogo de Construção"
    )