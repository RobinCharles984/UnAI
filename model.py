from unsloth import FastLanguageModel
import torch
import gc

model = None
tokenizer = None
MODO_ATUAL = None

def carregar_modelo_no_modo(modo_precisao="Q4"):
    global model, tokenizer, MODO_ATUAL

    if model is not None:
        print(f"Descarregando o modo {MODO_ATUAL} da memória de vídeo...")
        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    MODO_ATUAL = modo_precisao.upper()
    max_seq_length = 4096
    model_name = "unsloth/Qwen2-7B-Instruct-bnb-4bit"

    if MODO_ATUAL == "Q4":
        load_in_4bit = True
        print("Carregando Qwen em Modo Q4 (Leve)")
    else:
        load_in_4bit = False
        print("Carregando Qwen em Modo NATIVA (FP16/BF16 - Força Máxima)")

    # Carrega o modelo base
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = torch.bfloat16, # Formato nativo das RTX modernas
        load_in_4bit = load_in_4bit,
    )

    # Aplica o LoRA de Alta Performance para a RTX 5060 Ti (ESSA FUNÇÃO SERVE SÓ PARA TREINAR)
    #model = FastLanguageModel.get_peft_model(
       # model,
       # r = 64, # Rank aumentado para maior capacidade de raciocínio
       # target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
       # lora_alpha = 128,
       # lora_dropout = 0,
       # bias = "none",
       # use_gradient_checkpointing = "unsloth",
       # random_state = 3407,
    #)
    #print(f"Concluído! O Agent Charles está operando em modo: {MODO_ATUAL}\n")

# Inicializa por padrão ao importar
carregar_modelo_no_modo("Q4")