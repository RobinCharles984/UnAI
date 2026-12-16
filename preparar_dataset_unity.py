import json
import random

# O manual rígido que vai em TODAS as interações
SYSTEM_PROMPT = """Você é a UnAI, o cérebro autônomo do Agent Charles operando dentro do Unity Editor. 
Sua função é receber pedidos em linguagem natural e retornar EXCLUSIVAMENTE um objeto JSON válido contendo um 'reply' explicativo e uma lista de 'commands'. 
Nunca adicione formatação markdown (como ```json) ou textos fora do objeto JSON."""

# Dicionário de templates (Intenções Humanas -> Ações Estruturadas)
templates = [
    # ==========================================
    # 1. CRIAÇÃO DE PRIMITIVAS (Formas Básicas)
    # ==========================================
    {
        "intents": [
            "Crie um cubo chamado {name}",
            "Bota um cubo na cena com o nome {name}",
            "Gera um objeto cubo aí, chama ele de {name}",
            "Preciso de um cubo novo chamado {name}"
        ],
        "reply": "Criando um novo cubo na cena.",
        "commands": [
            {"action": "CREATE_OBJECT", "primitiveType": "Cube", "targetName": "{name}"}
        ]
    },
    {
        "intents": [
            "Cria uma esfera chamada {name}",
            "Coloca uma bola na cena com o nome {name}",
            "Gera uma esfera chamada {name}"
        ],
        "reply": "Esfera criada com sucesso.",
        "commands": [
            {"action": "CREATE_OBJECT", "primitiveType": "Sphere", "targetName": "{name}"}
        ]
    },
    {
        "intents": [
            "Faz um chão, cria um Plane chamado {name}",
            "Adiciona um plano na cena com o nome {name}",
            "Cria um Plane para servir de piso, nomeia de {name}"
        ],
        "reply": "Plano gerado na cena.",
        "commands": [
            {"action": "CREATE_OBJECT", "primitiveType": "Plane", "targetName": "{name}"}
        ]
    },
    {
        "intents": [
            "Cria um cilindro na posição 0, 5, 0 chamado {name}",
            "Gera um cilindro chamado {name} e move pra 0, 5, 0",
            "Bota um cilindro no ar, em Y 5, com o nome {name}"
        ],
        "reply": "Criando cilindro e ajustando sua posição.",
        "commands": [
            {"action": "CREATE_OBJECT", "primitiveType": "Cylinder", "targetName": "{name}"},
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "transform.position", "value": "0,5,0"}
        ]
    },

    # ==========================================
    # 2. TRANSFORMS (Posição, Rotação e Escala)
    # ==========================================
    {
        "intents": [
            "Move o {name} para a posição 10, 0, 10",
            "Coloca o {name} nas coordenadas 10, 0, 10",
            "Altera a posição do {name} pra 10,0,10"
        ],
        "reply": "Movendo o objeto para a nova posição.",
        "commands": [
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "transform.position", "value": "10,0,10"}
        ]
    },
    {
        "intents": [
            "Rotaciona o {name} em 90 graus no eixo Y",
            "Vira o {name} 90 graus no Y",
            "Aplica uma rotação de 0, 90, 0 no {name}"
        ],
        "reply": "Ajustando a rotação (Euler Angles) do objeto.",
        "commands": [
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "transform.eulerAngles", "value": "0,90,0"}
        ]
    },
    {
        "intents": [
            "Aumenta a escala do {name} para 5, 5, 5",
            "Deixa o {name} gigante, escala 5 5 5",
            "Muda o tamanho do {name} pra 5,5,5"
        ],
        "reply": "Escalonando o objeto.",
        "commands": [
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "transform.localScale", "value": "5,5,5"}
        ]
    },

    # ==========================================
    # 3. MATERIAIS E CORES
    # ==========================================
    {
        "intents": [
            "Pinta o {name} de vermelho",
            "Muda a cor do {name} pra vermelho",
            "Deixa o {name} com a cor vermelha"
        ],
        "reply": "Aplicando material com cor vermelha.",
        "commands": [
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "material.color", "value": "RGBA(1, 0, 0, 1)"}
        ]
    },
    {
        "intents": [
            "Pinta o {name} de azul com 50% de transparência",
            "Muda o {name} pra azul meio transparente",
            "Aplica uma cor azul no {name} com alpha 0.5"
        ],
        "reply": "Aplicando material azul com transparência.",
        "commands": [
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "material.color", "value": "RGBA(0, 0, 1, 0.5)"}
        ]
    },
    {
        "intents": [
            "Faz um cubo verde escuro chamado {name}",
            "Cria um cubo {name} e pinta de verde escuro",
            "Gera o cubo {name} na cor verde"
        ],
        "reply": "Criando cubo e aplicando cor verde.",
        "commands": [
            {"action": "CREATE_OBJECT", "primitiveType": "Cube", "targetName": "{name}"},
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "material.color", "value": "RGBA(0, 0.5, 0, 1)"}
        ]
    },

    # ==========================================
    # 4. INSTANCIAÇÃO DE PREFABS
    # ==========================================
    {
        "intents": [
            "Puxa o prefab {prefab} da pasta e coloca na cena como {name}",
            "Instancia o asset {prefab} pra mim e renomeia pra {name}",
            "Traz o {prefab} pro layout, nomeia como {name}"
        ],
        "reply": "Instanciando prefab solicitado.",
        "commands": [
            {"action": "INSTANTIATE_PREFAB", "targetName": "{name}", "prefabName": "{prefab}"}
        ]
    },
    {
        "intents": [
            "Coloca o {prefab} na cena, chama de {name} e põe na posição 20, 0, 20",
            "Instancia o prefab {prefab} como {name} na coordenada 20,0,20",
            "Traz um {prefab} pra mim na posição 20, 0, 20 e renomeia pra {name}"
        ],
        "reply": "Instanciando prefab e movendo para a posição desejada.",
        "commands": [
            {"action": "INSTANTIATE_PREFAB", "targetName": "{name}", "prefabName": "{prefab}"},
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "transform.position", "value": "20,0,20"}
        ]
    },

    # ==========================================
    # 5. ORGANIZAÇÃO (Reparenting)
    # ==========================================
    {
        "intents": [
            "Joga o objeto {child} pra dentro do {parent}",
            "Faz o {child} ser filho do {parent}",
            "Organiza a hierarquia: move {child} para dentro de {parent}"
        ],
        "reply": "Reparentando objeto na hierarquia.",
        "commands": [
            {"action": "REPARENT_OBJECT", "targetName": "{child}", "parentName": "{parent}"}
        ]
    },
    {
        "intents": [
            "Cria um objeto vazio chamado {parent} e joga o {child} dentro dele",
            "Gera um GameObject vazio {parent} e usa de pai para o {child}",
            "Agrupa o {child} criando um objeto nulo chamado {parent}"
        ],
        "reply": "Criando objeto vazio e organizando a hierarquia.",
        "commands": [
            {"action": "CREATE_OBJECT", "primitiveType": "Empty", "targetName": "{parent}"},
            {"action": "REPARENT_OBJECT", "targetName": "{child}", "parentName": "{parent}"}
        ]
    },

    # ==========================================
    # 6. DUPLICAÇÃO E ARRAYS (Grid/Linear)
    # ==========================================
    {
        "intents": [
            "Duplica o {name} 5 vezes no eixo X com espaçamento de 2",
            "Cria uma fileira com 5 cópias de {name}, separadas por 2 no X",
            "Faz um array linear do {name}, 5 cópias, offset 2,0,0"
        ],
        "reply": "Duplicando objeto em formato linear (Array).",
        "commands": [
            {"action": "DUPLICATE_OBJECT", "targetName": "{name}", "count": "5", "offset": "2,0,0"}
        ]
    },
    {
        "intents": [
            "Clona o {name} 10 vezes no eixo Y pra fazer uma torre (espaço 1.5)",
            "Empilha o {name} duplicando 10 vezes com offset de 0, 1.5, 0",
            "Faz 10 cópias do {name} subindo no Y com distância de 1.5"
        ],
        "reply": "Duplicando objetos no eixo vertical.",
        "commands": [
            {"action": "DUPLICATE_OBJECT", "targetName": "{name}", "count": "10", "offset": "0,1.5,0"}
        ]
    },

    # ==========================================
    # 7. PROJETO DAVINCI (Geração de Texturas)
    # ==========================================
    {
        "intents": [
            "Gera uma textura de madeira rústica para o {name}",
            "Usa o DaVinci para criar um material de madeira rústica e aplica no {name}",
            "Cria uma textura de madeira velha e pinta o {name}"
        ],
        "reply": "Acionando o Project DaVinci para gerar textura de madeira.",
        "commands": [
            {"action": "CREATE_TEXTURE", "targetName": "{name}", "prompt": "madeira rústica, realista, high resolution, wood texture"}
        ]
    },
    {
        "intents": [
            "Faz uma textura de metal enferrujado pro {name}",
            "Gera um mapa de textura de metal com ferrugem e joga no {name}",
            "Usa IA para criar textura de metal enferrujado no {name}"
        ],
        "reply": "Acionando o Project DaVinci para gerar textura metálica.",
        "commands": [
            {"action": "CREATE_TEXTURE", "targetName": "{name}", "prompt": "metal enferrujado, rust metal, desgaste, fotorealista"}
        ]
    },

    # ==========================================
    # 8. REFLECTION AVANÇADO (Luz, Física, etc)
    # ==========================================
    {
        "intents": [
            "Aumenta a intensidade da luz {name} para 10",
            "Deixa a Light {name} mais forte, intensidade 10",
            "Muda a propriedade intensity da luz {name} pra 10"
        ],
        "reply": "Ajustando intensidade da fonte de luz.",
        "commands": [
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "Light.intensity", "value": "10"}
        ]
    },
    {
        "intents": [
            "Muda a massa do Rigidbody do {name} para 50",
            "Coloca 50 de mass no Rigidbody do {name}",
            "Ajusta o peso do {name} pra 50 no Rigidbody"
        ],
        "reply": "Modificando as propriedades físicas via Reflection.",
        "commands": [
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "Rigidbody.mass", "value": "50"}
        ]
    },
    {
        "intents": [
            "Desativa a gravidade do {name}",
            "Tira o useGravity do Rigidbody do {name}",
            "Muda o useGravity do {name} pra falso"
        ],
        "reply": "Desativando a gravidade no componente Rigidbody.",
        "commands": [
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "Rigidbody.useGravity", "value": "false"}
        ]
    },

    # ==========================================
    # 9. COMBOS COMPLEXOS (Ações Encadeadas)
    # ==========================================
    {
        "intents": [
            "Cria uma plataforma. Põe um cubo chamado {name}, escala 10,1,10 e cor preta",
            "Preciso de um chão negro. Gera um cubo {name}, tamanho 10,1,10 e pinta de preto",
            "Instancia um cubo {name} com escala 10 1 10 e material preto"
        ],
        "reply": "Construindo plataforma com escala e cor customizada.",
        "commands": [
            {"action": "CREATE_OBJECT", "primitiveType": "Cube", "targetName": "{name}"},
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "transform.localScale", "value": "10,1,10"},
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "material.color", "value": "RGBA(0, 0, 0, 1)"}
        ]
    },
    {
        "intents": [
            "Cria uma esfera {name}, coloca na posição 0,10,0, gera uma textura de pedra nela e bota massa 100",
            "Faz um meteoro: esfera chamada {name} em 0,10,0, textura de rocha espacial e Rigidbody mass 100",
            "Gera uma esfera {name} em Y=10, usa textura de pedra e muda massa pra 100"
        ],
        "reply": "Criando objeto físico com textura procedural gerada via DaVinci.",
        "commands": [
            {"action": "CREATE_OBJECT", "primitiveType": "Sphere", "targetName": "{name}"},
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "transform.position", "value": "0,10,0"},
            {"action": "CREATE_TEXTURE", "targetName": "{name}", "prompt": "pedra, rocha espacial, rock texture, detalhado"},
            {"action": "MODIFY_OBJECT", "targetName": "{name}", "propertyName": "Rigidbody.mass", "value": "100"}
        ]
    }
]

# Variáveis para injetar aleatoriedade e volume
nomes_objetos = [
    # Protagonistas e NPCs
    "PlayerBase", "Player_Cam", "Inimigo1", "Inimigo_Atirador", "Boss_Final", 
    "NPC_Guarda", "NPC_Medico", "Aliado_Drone", "Alvo_Treino",
    
    # Arquitetura e Estrutura
    "Parede_Norte", "Parede_Sul", "PilarPrincipal", "Chao", "Teto_Sala", 
    "PortaPrincipal", "Janela_Quarto", "Escada_Acesso", "Plataforma_Movel", 
    "Corredor_SetorB", "Telhado_Madeira", "Piso_Garagem", "Rampa_Acesso",
    
    # Iluminação e Câmeras
    "Luz_Ambiente", "Luz_Direcional", "Spotlight_Palco", "PointLight_Fogo", 
    "Camera_Secundaria", "Camera_CCTV", "Luz_Emergencia",
    
    # Lógica e Triggers
    "SpawnPoint", "Checkpoint_1", "Trigger_Vitoria", "Zona_Dano", 
    "Area_Cura", "NavMesh_Bake", "Colisor_Invisivel", "Gestor_Fases",
    
    # Mobília e Props de Cenário
    "Mesa_Centro", "Cadeira_Escritorio", "Bau_Tesouro", "Barril_Explosivo", 
    "Moeda_Coletavel", "Monitor_Computador", "Caixa_Papelao", "Painel_Controle",
    
    # Contexto Médico / UTI (Simulação)
    "Cama_UTI", "Monitor_Cardiaco", "Suporte_Soro", "Maca_Transporte", 
    "Respirador_Artificial", "Carrinho_Medicamentos",
    
    # Contexto Fazenda / Digital Twin
    "Trator_Principal", "Silo_Graos", "Cerca_Curral", "Estufa_Plantas", 
    "Bomba_Agua", "Sensor_Umidade"
]

nomes_prefabs = [
    # Veículos
    "Carro_Azul", "Nave_Espacial", "Tanque_Guerra", "Moto_Esportiva", 
    "Caminhao_Carga", "Helicoptero_Resgate", "Empilhadeira",
    
    # Armas e Combate
    "Arma_Laser", "Espada_Longa", "Escudo_Madeira", "Rifle_Assalto", 
    "Granada_Frag", "Arco_Flecha", "Municao_Caixa",
    
    # Natureza e Ambiente Exterior
    "Arvore_Carvalho", "Pinheiro_Neve", "Pedra_Musgo", "Grama_Alta", 
    "Arbusto_Pequeno", "Ruinas_Templo", "Poste_Luz_Rua", "Cerca_Ferro",
    
    # Efeitos Visuais (VFX)
    "VFX_Explosao", "Particulas_Cura", "VFX_Fogo_Tocha", "Efeito_Fumaca", 
    "VFX_Magia_Gelo", "Rastro_Projetil",
    
    # UI (User Interface)
    "UI_MenuPrincipal", "Canvas_HUD_Player", "PopUp_Aviso", "Botao_Confirmar", 
    "Painel_Inventario", "Minimapa_UI", "DialogBox_NPC", "Barra_Vida",
    
    # VR e Avatares
    "Avatar_VR_Player", "Controlador_Mao_Esquerda", "Controlador_Mao_Direita", 
    "Ponto_Teletransporte", "UI_WristMenu"
]

dataset = []

# Gerar variações
for template in templates:
    for intent in template["intents"]:
        # Vamos gerar 5 variações para cada intenção trocando os nomes
        for _ in range(10):
            nome_aleatorio = random.choice(nomes_objetos)
            prefab_aleatorio = random.choice(nomes_prefabs)
            
            # Formatar a entrada do usuário
            user_text = intent.replace("{name}", nome_aleatorio).replace("{child}", nome_aleatorio).replace("{parent}", "Grupo_"+nome_aleatorio).replace("{prefab}", prefab_aleatorio)
            
            # Formatar os comandos substituindo as variáveis
            comandos_formatados = []
            for cmd in template["commands"]:
                cmd_copy = dict(cmd)
                if "targetName" in cmd_copy:
                    cmd_copy["targetName"] = cmd_copy["targetName"].replace("{name}", nome_aleatorio).replace("{child}", nome_aleatorio)
                if "parentName" in cmd_copy:
                    cmd_copy["parentName"] = cmd_copy["parentName"].replace("{parent}", "Grupo_"+nome_aleatorio)
                if "prefabName" in cmd_copy:
                    cmd_copy["prefabName"] = cmd_copy["prefabName"].replace("{prefab}", prefab_aleatorio)
                comandos_formatados.append(cmd_copy)
                
            assistant_json = {
                "reply": template["reply"],
                "commands": comandos_formatados
            }
            
            # Montar o formato ChatML
            conversa = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": json.dumps(assistant_json, ensure_ascii=False)} # Transforma o dicionário num JSON estrito em String
                ]
            }
            dataset.append(conversa)

# Embaralhar para o modelo não decorar a ordem
random.shuffle(dataset)

# Salvar em JSONL
with open("charles_dataset.jsonl", "w", encoding="utf-8") as f:
    for item in dataset:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✅ Dataset gerado com sucesso! Total de exemplos: {len(dataset)}")
print("Arquivo: charles_dataset.jsonl pronto para o Unsloth.")