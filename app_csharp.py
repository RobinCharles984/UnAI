from unsloth import FastLanguageModel
import torch

# 1. CARREGANDO O CÉREBRO TREINADO (O Base + O LoRA C#)
# O Unsloth é inteligente o suficiente para carregar a base e o seu LoRA juntos
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "agent_charles_cerebro_csharp", # Aponta para a pasta que acabamos de treinar!
    max_seq_length = 4096,
    dtype = None,
    load_in_4bit = True,
)

# Acelera a inferência nativamente
FastLanguageModel.for_inference(model)

def gerar_resposta(mensagem):
    conversa = [
        {"role": "system", "content": "Você é o Agent Charles, Desenvolvedor Sênior em C#. Retorne códigos completos e otimizados."},
        {"role": "user", "content": mensagem}
    ]
    
    inputs = tokenizer.apply_chat_template(
        conversa,
        tokenize = True,
        add_generation_prompt = True,
        return_dict = True,
        return_tensors = "pt"
    ).to("cuda")

    # 2. OS FREIOS ABS (Evita o loop infinito do _DetailTex_TexCoord)
    outputs = model.generate(
        **inputs,
        max_new_tokens = 2048,
        pad_token_id = tokenizer.eos_token_id,
        use_cache = True,
        temperature = 0.3,           # Mantém ele focado e técnico
        top_p = 0.9,
        repetition_penalty = 1.18,   # <-- O FREIO: Pune severamente repetições de linhas quase iguais
        do_sample = True
    )
    
    tamanho_prompt = inputs["input_ids"].shape[1]
    resposta = tokenizer.decode(outputs[0][tamanho_prompt:], skip_special_tokens=True)
    return resposta

# Teste o mesmo prompt
prompt = "Faça um código C# para renderizar uma imagem na tela, deve ter singleton, classes, importar bibliotecas e usar métodos para renderizar a imagem"
print(gerar_resposta(prompt))