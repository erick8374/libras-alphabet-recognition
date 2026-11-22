# 🤟 Sistema de Reconhecimento do Alfabeto em Libras

Trabalho prático da disciplina **CCC309 – Processamento de Imagens e Visão Computacional** (UPF, 2026/2), ministrada pelo Prof. Dr. Rafael Rieder.

**Equipe:** Érick L. de Paula · Ana V. R. Vagner · Pedro K. dos Santos

📹 **Vídeo demonstrativo:** _[inserir link aqui]_

---

## 📌 Sobre o projeto

Aplicação com interface gráfica que reconhece, em tempo real, as letras do alfabeto manual da Língua Brasileira de Sinais (Libras). A entrada pode ser webcam, imagem ou vídeo. O sistema também junta as letras reconhecidas em palavras (soletração), para apoiar a comunicação com pessoas surdas e o aprendizado de Libras.

### Diferenciais

- Foco em **Libras**, que tem muito menos material disponível que a ASL.
- **Montagem de palavras**, com histórico e leitura em voz (TTS).
- **Visualização das etapas** do processamento de imagem na própria interface.
- Inferência de deep learning pelo **módulo `cv2.dnn` do OpenCV** (modelo ONNX), com suporte opcional ao backend CUDA.

---

## 🧠 Pipeline

```
Entrada (webcam / imagem / vídeo / pasta)
 → Detecção da mão (MediaPipe Hands)
 → Recorte da região de interesse (ROI) com margem
 → Pré-processamento:
     CLAHE / equalização de histograma
     → segmentação de pele (YCrCb / HSV)
     → morfologia (erosão e dilatação)
     → redimensionamento e normalização
 → Classificação:
     CNN (ONNX via cv2.dnn)  e/ou  MLP sobre os 21 landmarks da mão
 → Pós-processamento: suavização temporal (voto nos últimos N quadros)
 → Montagem da palavra + exibição na interface
```

### Técnicas de processamento de imagens usadas

| Etapa | Técnica | Conteúdo da disciplina |
|---|---|---|
| Realce | CLAHE / equalização de histograma | Transformações de intensidade, histograma |
| Segmentação | Limiarização de pele em YCrCb/HSV | Imagens coloridas, segmentação |
| Limpeza da máscara | Erosão, dilatação, abertura e fechamento | Operações morfológicas |
| Normalização | Redimensionamento e normalização de intensidade | Amostragem, normalização |
| Reconhecimento | CNN e MLP | Reconhecimento de padrões e classificação |
| Rastreamento | Landmarks da mão quadro a quadro | Movimento e rastreamento |

### Escopo

- **Incluído:** letras estáticas do alfabeto manual de Libras.
- **Extra / limitação declarada:** letras com movimento (por exemplo, **J** e **Z**), que podem ser tratadas pela trajetória da ponta do dedo.

---

## ✅ Requisitos do trabalho

- [ ] Interface gráfica (GUI)
- [ ] Aplicabilidade prática para usuários finais
- [ ] Aplicação clara de técnicas de processamento de imagens (filtros, segmentação)
- [ ] Uso de Deep Learning e/ou CUDA com OpenCV
- [ ] Suporte a entradas diferentes das testadas (webcam, imagem, vídeo, pasta)
- [ ] Vídeo demonstrativo de 30 a 60 segundos, com link neste README
- [ ] Commits de **todos** os integrantes, com contribuição equilibrada
- [ ] Repositório com somente código-fonte e dependências (sem dataset ou arquivos pesados)

### Critérios de avaliação (peso 6)

| Critério | Peso | Como o projeto atende |
|---|---|---|
| Originalidade do software | 1,5 | Libras + montagem de palavras + TTS |
| Aplicação de filtros e técnicas | 1,0 | CLAHE, segmentação de pele, morfologia, normalização, todos visíveis na interface |
| Qualidade da interface e desempenho | 1,0 | Interface com letra prevista, confiança, FPS e visualização das etapas |
| Complexidade da abordagem | 1,0 | CNN via `cv2.dnn` (ONNX/CUDA) comparada com MLP sobre landmarks |
| Demo em vídeo | 0,5 | Vídeo de 30 a 60 s |
| Domínio e apresentação do conteúdo | 1,0 | Todos os integrantes dominam o pipeline completo |

---

## 👥 Divisão de tarefas

| Integrante | Responsabilidades |
|---|---|
| **Érick** | Modelos: treino da CNN e do MLP, exportação para ONNX, inferência com `cv2.dnn` (CPU/CUDA) |
| **Ana** | Interface: GUI, entradas múltiplas (webcam, imagem, vídeo, pasta), visualização das etapas, montagem de palavras |
| **Pedro** | Dados e avaliação: coleta do dataset, pré-processamento, métricas (matriz de confusão, acurácia, FPS) e vídeo |

---

## 🗓️ Cronograma

| Data | Meta | Status |
|---|---|---|
| 14–15/11 | Fechar escopo, organizar o repositório (pastas, README, issues) e primeiro protótipo com MediaPipe | ⬜ |
| **16/11** (sprint em aula) | Pipeline mínimo de ponta a ponta: webcam → letra na tela | ⬜ |
| 17–21/11 | Coleta do dataset, treino dos modelos, primeira versão da interface, etapas de pré-processamento visíveis | ⬜ |
| **23/11** (sprint em aula) | **Congelar funcionalidades.** Testes com pessoas de fora do grupo e imagens novas | ⬜ |
| 24–27/11 | Métricas de avaliação, montagem de palavras, polimento da interface, tratamento de erros, README completo | ⬜ |
| 28/11 | Gravar o vídeo (30–60 s) e inserir o link no README | ⬜ |
| 29/11 | Ensaio cronometrado da apresentação e preparação do plano B | ⬜ |
| **30/11** | **Apresentação final** | ⬜ |

Legenda: ⬜ pendente · 🟨 em andamento · ✅ concluído

---

## 🎤 Roteiro da apresentação (até 10 minutos)

1. **Problema e motivação** (1 min): acessibilidade e comunicação com pessoas surdas.
2. **Pipeline** (2 min): diagrama e etapas mostradas na interface.
3. **Demonstração ao vivo** (4 min): soletrar uma palavra; carregar uma imagem e um vídeo.
4. **Resultados** (1,5 min): matriz de confusão, acurácia, FPS e comparação CNN × MLP.
5. **Limitações e próximos passos** (0,5 min): letras com movimento, variação de iluminação.
6. **Tempo livre** para o professor testar com outras imagens e fazer perguntas.

**Plano B:** levar o vídeo demonstrativo e imagens de teste salvos localmente, caso a webcam ou a iluminação da sala falhe.

---

## 📂 Estrutura do repositório

```
libras-alphabet-recognition/
├── src/
│   ├── preprocessing.py   # CLAHE, segmentação de pele, morfologia, ROI
│   ├── detector.py        # detecção da mão e landmarks (MediaPipe)
│   ├── classifier.py      # inferência CNN (cv2.dnn) e MLP
│   ├── gui.py             # interface gráfica
│   └── main.py            # ponto de entrada
├── training/              # scripts de coleta, treino e exportação para ONNX
├── models/                # modelos leves (.onnx) ou link para download
├── samples/               # poucas imagens de exemplo para teste
├── requirements.txt
└── README.md
```

---

## ▶️ Como executar

```bash
# 1. Clonar o repositório
git clone https://github.com/erick8374/libras-alphabet-recognition.git
cd libras-alphabet-recognition

# 2. Criar ambiente virtual e instalar dependências
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Executar
python src/main.py
```

**Principais dependências:** Python 3.10+, OpenCV, MediaPipe, NumPy, PyTorch ou TensorFlow (somente para treino).

---

## 📊 Resultados

_[Preencher após a avaliação: acurácia por modelo, matriz de confusão, FPS em CPU e GPU.]_

| Modelo | Acurácia | FPS (CPU) | FPS (GPU) |
|---|---|---|---|
| MLP (landmarks) | – | – | – |
| CNN (ONNX / cv2.dnn) | – | – | – |

---

## 📚 Referências

- Documentação do OpenCV: https://docs.opencv.org/
- Módulo DNN do OpenCV: https://docs.opencv.org/5.0/tutorials/dnn/table_of_content_dnn.html
- LearnOpenCV: https://learnopencv.com/
- MediaPipe Hands: https://developers.google.com/mediapipe