from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from unsloth import FastLanguageModel
import torch
import uvicorn
import re 
import gc

app = FastAPI(title="UnAI - Agent Charles Core")

print("🧠 Inicializando Motor UnAI (Llama 3.1 8B Instruct)...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Meta-Llama-3.1-8B-Instruct", 
    max_seq_length = 4096,
    dtype = torch.bfloat16,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)

# Define o pad_token explicitamente para silenciar o aviso no terminal
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("✅ Servidor UnAI Agent Online e Aguardando a Unity!")

class RequestPayload(BaseModel):
    intent: str

def extrair_json_puro(texto_bruto):
    match = re.search(r'\{.*\}|\[.*\]', texto_bruto, re.DOTALL)
    if match:
        json_str = match.group(0)
        # Remove aspas simples internas parasitas: ex: "'0,0,0'" vira "0,0,0"
        json_str = re.sub(r"'\s*([^']+?)\s*'", r"\1", json_str)
        return json_str
    return texto_bruto

@app.post("/ask")
def process_command(payload: RequestPayload):
    messages = [
        {"role": "user", "content": payload.intent}
    ]
    
    # return_dict=True gera o 'input_ids' e o 'attention_mask' necessários
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True, 
        truncation=True,
        max_length=4096
    ).to("cuda")
    
    # Isola o tamanho do prompt para recortar a resposta corretamente
    input_length = inputs["input_ids"].shape[1]
    
    with torch.no_grad():
        # Desempacota **inputs para enviar a máscara de atenção junto com os IDs
        outputs = model.generate(
            **inputs, 
            max_new_tokens=1500, 
            use_cache=True,
            temperature=0.1,
            repetition_penalty=1.0, # 1.0 permite chaves repetidas em arrays JSON
            pad_token_id=tokenizer.pad_token_id
        )
    
    # Recorta o prompt original da string gerada
    resposta_bruta = tokenizer.batch_decode(outputs[:, input_length:], skip_special_tokens=True)[0]
    resposta_limpa = extrair_json_puro(resposta_bruta)
    
    # Faxina agressiva de memória VRAM
    del inputs
    del outputs
    gc.collect()
    torch.cuda.empty_cache()
    
    return {"response": resposta_limpa, "mode_used": "RawAgent_Llama3.1"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)