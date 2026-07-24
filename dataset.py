from datasets import load_dataset, concatenate_datasets
from deep_translator import GoogleTranslator
from tqdm import tqdm
import json
import os
import time

# Lista de todos os repositórios que vão compor a mente do Charles
DATASETS_HF = [
    "AmnaHassan/Unity-Engine-CSharp-Code-and-Game-Design-Document-Code-Pairs-Mix-and-Jam",
    "ibranze/codellama_unity3d_v2",
    "supergoose/buzz_sources_244_unity3d-asset",
    "ElvenSlayer/UnityData",
    "ibranze/codellama_unity3d_v1",
    "ibranze/codellama_unity3d_test_20",
    "Hypersniper/unity_api_2022_3"
]

# Inicializa o tradutor (Gratuito)
tradutor = GoogleTranslator(source='en', target='pt')

def traduzir_texto(texto):
    """ Tenta traduzir, se a API bloquear, retorna o original (evita que o script quebre). """
    if not texto or len(texto.strip()) < 3: return texto
    try:
        # Pega no máximo os primeiros 4900 caracteres para não estourar o limite da API
        return tradutor.translate(texto[:4900])
    except Exception as e:
        time.sleep(1) # Espera 1 segundo se tomar Rate Limit
        return texto

def padronizar_linhas(exemplo):
    """
    Cada dataset na Hugging Face tem colunas diferentes (instruction, input, text, etc).
    Essa função varre a linha e caça a pergunta e a resposta.
    """
    pergunta = ""
    resposta = ""

    # Caça a Pergunta
    if "instruction" in exemplo:
        pergunta = str(exemplo["instruction"])
        if "input" in exemplo and exemplo["input"]:
            pergunta += "\n" + str(exemplo["input"])
    elif "question" in exemplo:
        pergunta = str(exemplo["question"])
    elif "prompt" in exemplo:
        pergunta = str(exemplo["prompt"])

    # Caça a Resposta (Código C#)
    if "output" in exemplo:
        resposta = str(exemplo["output"])
    elif "answer" in exemplo:
        resposta = str(exemplo["answer"])
    elif "response" in exemplo:
        resposta = str(exemplo["response"])
    elif "text" in exemplo:
        # Se for um dataset de texto corrido (como documentação), joga tudo na resposta
        resposta = str(exemplo["text"])

    return {"pergunta": pergunta, "resposta": resposta}

def main():
    print("🔄 Baixando e unificando as 7 bases de dados da Hugging Face...")
    datasets_baixados = []
    
    for repo in DATASETS_HF:
        try:
            print(f"Baixando: {repo}...")
            # Puxa o split de treino
            ds = load_dataset(repo, split="train")
            # Padroniza as colunas imediatamente
            ds = ds.map(padronizar_linhas, remove_columns=ds.column_names)
            datasets_baixados.append(ds)
        except Exception as e:
            print(f"⚠️ Erro ao baixar {repo}: {e}")

    # Junta todos os datasets em um só
    dataset_gigante = concatenate_datasets(datasets_baixados)
    
    # Filtra linhas vazias ou defeituosas
    dataset_gigante = dataset_gigante.filter(lambda x: len(x["pergunta"]) > 5 and len(x["resposta"]) > 10)
    
    print(f"\n📊 Total de linhas unificadas: {len(dataset_gigante)}")
    
    # Vamos limitar a 20.000 linhas caso os datasets combinados sejam maiores
    MAX_LINHAS = 20000
    if len(dataset_gigante) > MAX_LINHAS:
        dataset_gigante = dataset_gigante.select(range(MAX_LINHAS))
        print(f"✂️ Reduzido para {MAX_LINHAS} linhas para foco em qualidade.")

    print("\n🌐 Iniciando a Tradução Inteligente (Apenas Contexto Humano) e Formatação ChatML...")
    print("Isso pode demorar bastante dependendo da sua internet e da API do Google.")
    
    ARQUIVO_FINAL = "dataset_charles_ptbr.jsonl"
    
    # Limpa o arquivo se já existir
    if os.path.exists(ARQUIVO_FINAL):
        os.remove(ARQUIVO_FINAL)

    with open(ARQUIVO_FINAL, "a", encoding="utf-8") as f:
        # Usamos o tqdm para mostrar uma barra de progresso no terminal
        for linha in tqdm(dataset_gigante, desc="Processando e Traduzindo"):
            
            # Traduz a pergunta para o Charles entender em Português
            pergunta_ptbr = traduzir_texto(linha["pergunta"])
            
            # A resposta (Código Unity/C#) FICA EM INGLÊS TÉCNICO para não quebrar a sintaxe
            resposta_codigo = linha["resposta"]

            # Formata para a estrutura exata que o SFTTrainer espera
            linha_formatada = {
                "text": f"<|im_start|>system\nVocê é o Agent Charles, um especialista sênior em Unity 3D e C# da Metacare Land.<|im_end|>\n<|im_start|>user\n{pergunta_ptbr}<|im_end|>\n<|im_start|>assistant\n{resposta_codigo}<|im_end|>"
            }
            
            f.write(json.dumps(linha_formatada, ensure_ascii=False) + "\n")

    print(f"\n✅ SUCESSO! Dataset gerado em: {ARQUIVO_FINAL}")
    print("Agora você pode apontar o 'train.py' para este arquivo.")

if __name__ == "__main__":
    main()