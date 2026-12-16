import json
import random

# Arquitetura raiz da IA (O System Prompt Definitivo)
SYSTEM_PROMPT = """Você é o Agent Charles, IA proprietária especialista em Unity e C#.
Regras estritas:
1. Responda sempre em Português.
2. Para gerar/modificar objetos na cena, retorne um bloco JSON estrito dentro das tags <unity_command> e </unity_command>. O formato do JSON deve ser uma lista de ações: [{"action": "spawn", "prefab": "Nome", "position": [x, y, z], "rotation": [x, y, z]}].
3. Para códigos C#, retorne o script COMPLETO e funcional. NUNCA use //... ou omita partes do código."""

dataset = []

# --- 1. GERADOR DE COMANDOS JSON (CENA UNITY) ---
objetos = ["WoodBox", "StoneWall", "Enemy_Goblin", "PlayerSpawn", "HealthPotion", "Coin", "Tree_Oak"]
acoes = ["spawn", "move", "destroy"]
elogios = ["Entendido.", "Executando agora.", "Comando recebido. Gerando parâmetros.", "Perfeito. Construindo a cena."]

for _ in range(5000): # Gera 5.000 variações de manipulação de cena
    obj = random.choice(objetos)
    x, y, z = round(random.uniform(-10, 10), 1), round(random.uniform(0, 5), 1), round(random.uniform(-10, 10), 1)
    qtd = random.randint(1, 5)
    
    if qtd == 1:
        user_prompt = random.choice([
            f"Instancie um {obj} na posição {x}, {y}, {z}.",
            f"Coloque um {obj} na cena exatamente em {x}, {y}, {z}.",
            f"Crie um objeto {obj} nas coordenadas X:{x} Y:{y} Z:{z}."
        ])
        json_cmd = f'[\n  {{"action": "spawn", "prefab": "{obj}", "position": [{x}, {y}, {z}], "rotation": [0, 0, 0]}}\n]'
    else:
        user_prompt = random.choice([
            f"Crie uma pilha com {qtd} {obj} na posição {x}, {y}, {z}.",
            f"Gere {qtd} {obj} começando na coordenada {x}, {y}, {z}."
        ])
        # Gera o JSON empilhando os objetos no eixo Y
        json_cmd = "[\n" + ",\n".join([f'  {{"action": "spawn", "prefab": "{obj}", "position": [{x}, {round(y + i, 1)}, {z}], "rotation": [0, 0, 0]}}' for i in range(qtd)]) + "\n]"
    
    resposta = f"{random.choice(elogios)}\n<unity_command>\n{json_cmd}\n</unity_command>"
    dataset.append({"text": f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n<|user|>\n{user_prompt}<|end|>\n<|assistant|>\n{resposta}<|end|>"})

# --- 2. CÓDIGOS C# REAIS E COMPLETOS ---
# (Multiplicados para cimentar a regra de não resumir)
codigo_player = """using UnityEngine;
[RequireComponent(typeof(Rigidbody2D))]
public class PlayerMovement : MonoBehaviour {
    public float speed = 5f;
    public float jumpForce = 10f;
    private Rigidbody2D rb;
    private bool isGrounded;

    void Start() {
        rb = GetComponent<Rigidbody2D>();
    }

    void Update() {
        float h = Input.GetAxisRaw("Horizontal");
        rb.velocity = new Vector2(h * speed, rb.velocity.y);
        
        if (Input.GetButtonDown("Jump") && isGrounded) {
            rb.AddForce(new Vector2(0, jumpForce), ForceMode2D.Impulse);
            isGrounded = false;
        }
    }

    void OnCollisionEnter2D(Collision2D col) {
        if (col.gameObject.CompareTag("Ground")) isGrounded = true;
    }
}"""

for _ in range(1500): # 1.500 exemplos focados em scripts completos
    user_prompt = random.choice([
        "Crie o script de movimento do Player.",
        "Escreva um código C# completo para movimentar o personagem em 2D com pulo.",
        "Preciso do script do jogador para andar e pular. Não omita código."
    ])
    resposta = f"Aqui está o script completo para o movimento do Player. Certifique-se de atribuir a tag 'Ground' ao chão.\n\n```csharp\n{codigo_player}\n```"
    dataset.append({"text": f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n<|user|>\n{user_prompt}<|end|>\n<|assistant|>\n{resposta}<|end|>"})

# Embaralha os dados para o modelo não decorar a ordem
random.shuffle(dataset)

# Salva o arquivo mestre
with open("dataset_charles_master.jsonl", "w", encoding="utf-8") as f:
    for item in dataset:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✅ Arquivo dataset_charles_master.jsonl gerado com {len(dataset)} exemplos estruturados!")