# 1. Limpa instalações antigas e instala o PyTorch com CUDA 12.1 (Suporte NVIDIA)
pip uninstall torch torchvision torchaudio -y
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 2. Instala as dependências travadas no passado para evitar o bug do torchao
pip install transformers==4.46.3 torchao==0.7.0 trl peft accelerate bitsandbytes datasets

# 3. Instala o Unsloth nativo para o Windows
pip install "unsloth[cu121-torch250] @ git+https://github.com/unslothai/unsloth.git"

pip install datasets deep-translator tqdm