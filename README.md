# 🖐️ Sistema de Reconhecimento de Gestos & Laboratório de Visão Computacional

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![MediaPipe](https://img.shields.io/badge/MEDIAPIPE-00C1AD?style=for-the-badge&logo=mediapipe&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/jupyter-%23FA0F00.svg?style=for-the-badge&logo=jupyter&logoColor=white)

Este repositório é um ecossistema completo e modular para o desenvolvimento de soluções personalizadas em Visão Computacional. Ele combina o poder do rastreamento de mãos do **MediaPipe** com classificadores de Machine Learning do **Scikit-Learn**, permitindo ir além dos gestos pré-definidos e criar aplicações sob medida.

---

## 📋 Visão Geral do Projeto

Diferente de sistemas estáticos, este projeto oferece um pipeline de ponta a ponta:
1.  **Captura de Dados**: Ferramentas para gerar seu próprio dataset com precisão milimétrica.
2.  **Inteligência**: Treinamento de modelos que entendem gestos específicos do seu domínio.
3.  **Inferência**: Execução em tempo real com baixa latência e alta confiança.

---

## 🛠️ Stack Tecnológica

O projeto utiliza o que há de mais eficiente no ecossistema Python:
- **MediaPipe**: Extração robusta de landmarks de mão.
- **Scikit-Learn (Random Forest)**: Nosso motor de classificação inteligente.
- **OpenCV**: Gerenciamento de câmeras e UI de vídeo.
- **Pandas/NumPy**: Processamento vetorial de dados.
- **uv**: Gerenciamento de dependências e ambiente ultra-veloz.

---

## 🔄 Fluxo de Desenvolvimento

### 1. Coleta e Construção de Dataset (`record_gesture_data.py`)
Módulo responsável por gerar o arquivo `gesture_data.csv`.
- **Modos de Uso**:
    - `r`: Alterna o **Modo Contínuo**, registrando amostras automaticamente em alta velocidade.
    - `s`: Captura manual de frames específicos.
    - `q`: Encerra a sessão e consolida os dados.

### 2. Engenharia de Modelo (`train_gesture_classifier.py`)
Transforma os dados brutos em um classificador funcional.
- Avalia a precisão do modelo em um conjunto de teste inédito.
- Gera o arquivo `gesture_model.pkl` para ser usado na produção.

### 3. Reconhecimento em Tempo Real (`gesture_recognition_script.py`)
A integração final que roda nativamente na webcam.
- **Feedback Visual**: Exibe o reconhecimento customizado (Verde) e o padrão do Google (Amarelo) simultaneamente.
- **Filtro de Confiança**: Sistema integrado para evitar disparos falsos.

---

## 🔬 Laboratório Experimental (Notebooks)

Além do sistema principal, o repositório conta com implementações exploratórias de tecnologias estado-da-arte:

- **Classificação com TIMM** (`timm_classification.ipynb`): Uso de arquiteturas MobileNetV3 para classificação de imagens.
- **Detecção com YOLOS** (`yolos_detection.ipynb`): Objetos detectados via Transformers do Hugging Face.
- **Segmentação com CLIPSeg** (`clipseg_segmentation.ipynb`): Segmentação de imagem orientada por texto.
- **Visão Multimodal via Gemini** (`gemini_vision.ipynb`): Integração com modelos generativos do Google para análise contextual de imagens.

---

## ⚙️ Configuração e Execução

### Pré-requisitos e Instalação
Utilizamos o **uv** para gerenciar o ambiente com máxima agilidade.
```powershell
# Sincronizar o ambiente e dependências
uv sync
```

### Execução
1. Grave pelo menos 100 fotos de cada gesto com `record_gesture_data.py`.
2. Rode `train_gesture_classifier.py` para atualizar o "cérebro" do sistema.
3. Use `gesture_recognition_script.py` para o reconhecimento final.

---

## 📂 Organização do Projeto

- `record_gesture_data.py`: Gerador de dataset.
- `train_gesture_classifier.py`: Script de aprendizado de máquina.
- `gesture_recognition_script.py`: Script de inferência personalizada.
- `gesture_data.csv`: Sua base de dados de landmarks.
- `gesture_model.pkl`: O modelo treinado.
- `pyproject.toml`: Configurações de dependências.
