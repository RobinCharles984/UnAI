from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
import torch

print("🧠 Inicializando UnAI (Cérebro Unity)...")

# O Unsloth carrega o modelo base automaticamente e aplica o seu LoRA por cima
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "agent_charles_cerebro_unity", 
    max_seq_length = 2048,
    dtype = torch.bfloat16, # Hardware-friendly para RTX 5060 Ti
    load_in_4bit = False,
)

# Otimização extrema para velocidade de resposta (Dobra a velocidade)
FastLanguageModel.for_inference(model)

# Força o tokenizer a entender o padrão de Chat que usamos no treino
tokenizer = get_chat_template(
    tokenizer,
    chat_template="chatml",
)

SYSTEM_PROMPT = """Você é a UnAI, o cérebro autônomo do Agent Charles operando dentro do Unity Editor. 
Sua função é receber pedidos em linguagem natural e retornar EXCLUSIVAMENTE um objeto JSON válido. Nunca adicione textos fora do JSON.

REGRAS DO SCHEMA E DICIONÁRIO:
1. A resposta deve ter a chave "reply" e a chave "commands" (que DEVE ser obrigatoriamente um Array/Lista []).
2. Cada item dentro do array "commands" DEVE conter a chave "action".
3. Ações permitidas: CREATE_OBJECT, MODIFY_OBJECT, INSTANTIATE_PREFAB.

EXEMPLO DE ESTRUTURA ESPERADA (GABARITO):
{
  "reply": "Explicando o que vou fazer.",
  "commands": [
    { "action": "CREATE_OBJECT", "primitiveType": "Cube", "targetName": "NomeDoObjeto" },
    { "action": "MODIFY_OBJECT", "targetName": "NomeDoObjeto", "propertyName": "transform.position", "value": "x,y,z" },
    { "action": "MODIFY_OBJECT", "targetName": "NomeDoObjeto", "propertyName": "material.color", "value": "RGBA(r, g, b, a)" }
  ]
}"""

comando_usuario = "Cria um cubo chamado Bloco_Magico, joga pra posição 0,10,0 e pinta de verde"

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": comando_usuario}
]

print(f"\n🕹️ Comando do Usuário: {comando_usuario}")
print("⏳ Processando (Gerando Ações)...\n")

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize = True,
    add_generation_prompt = True,
    return_tensors = "pt",
).to("cuda")

# Temperatura 0.1 é o segredo para JSON não alucinar chaves inexistentes
outputs = model.generate(
    input_ids = inputs, 
    max_new_tokens = 512, 
    use_cache = True,
    temperature = 0.1,
)

resposta_json = tokenizer.batch_decode(outputs[:, inputs.shape[1]:], skip_special_tokens=True)[0]

print("🤖 Resposta da UnAI (Formato Agent Charles):")
print("-" * 50)
print(resposta_json)
print("-" * 50)