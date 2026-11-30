# Manual do projeto

Este manual explica o que cada arquivo faz, como um quadro percorre o sistema, como retreinar os modelos e quais conteúdos da disciplina cada técnica aplica. Para instalar e executar, veja o [README](../README.md).

## 1. Visão geral

O projeto tem duas partes independentes:

| Parte | Pasta | Precisa de | Produz / usa |
|---|---|---|---|
| **Aplicação** | `src/` | OpenCV, MediaPipe, NumPy, Pillow | Usa os modelos prontos de `models/` |
| **Treino** | `training/` | + PyTorch, scikit-learn, matplotlib | Gera os modelos `.onnx` + `.json` em `models/` |

A aplicação nunca importa o PyTorch. Os modelos são treinados em PyTorch, exportados para ONNX e executados pelo `cv2.dnn` do OpenCV.

```
libras-alphabet-recognition/
├── src/                     aplicação
│   ├── main.py              ponto de entrada (linha de comando)
│   ├── gui.py               interface gráfica (Tkinter)
│   ├── detector.py          detecção da mão (MediaPipe)
│   ├── preprocessing.py     etapas de processamento de imagem
│   ├── classifier.py        inferência dos modelos (cv2.dnn) e voto temporal
│   └── words.py             montagem de palavras
├── training/                treino e avaliação
│   ├── common.py            caminhos e utilitários compartilhados
│   ├── extract_landmarks.py fotos → landmarks.csv + recortes + divisão treino/val/teste
│   ├── train_mlp.py         treina o MLP e exporta para ONNX
│   ├── train_cnn.py         treina a CNN e exporta para ONNX
│   ├── evaluate.py          avalia os modelos em outro dataset
│   ├── benchmark.py         mede tempo e FPS no cv2.dnn
│   ├── demo_webcam.py       demo em janela OpenCV (sem a GUI)
│   └── reports/             matrizes de confusão, curvas e relatórios
├── models/                  modelos treinados (.onnx + .json)
└── docs/MANUAL.md           este arquivo
```

## 2. Arquivos da aplicação (`src/`)

### `main.py`
Lê os argumentos (`--source`, `--cuda`, `--models`) e chama `gui.run()`. Com `--source` a interface já abre a webcam, a imagem, o vídeo ou a pasta indicada.

### `gui.py`
Interface em Tkinter. Partes principais:

| Classe / função | Função |
|---|---|
| `load_models()` | Carrega todos os `.onnx` de `models/`. Pelo `.json` decide se é CNN (tem `input_size`) ou MLP. O MLP vira o modelo principal. |
| `Recognizer.analyze()` | Processa um quadro: detecta a mão, recorta a ROI, roda as 9 etapas de `preprocessing.py` e chama os modelos. Devolve um `Analysis` com tudo e os tempos de cada etapa. |
| `annotate()` | Desenha o esqueleto da mão, a caixa do recorte e a letra sobre o quadro. |
| `Speaker` | Leitura em voz com `pyttsx3`, numa thread separada para não travar a interface. |
| `App` | Janela: barra de ferramentas (webcam, imagem, vídeo, pasta, pausar, salvar), faixa com as etapas, painel lateral (letra, confiança, top-3, comparação entre modelos, histórico, ajustes dos filtros, lote) e barra da palavra. |
| `App._loop()` | Laço chamado pelo `root.after()`: lê o próximo quadro, processa e redesenha. |
| `App._batch_step()` | Modo pasta: processa uma imagem por vez. Se as subpastas tiverem o nome da letra, calcula a acurácia e permite exportar CSV. |

### `detector.py`
`HandLandmarks` encapsula o MediaPipe Hands (uma mão). Recebe um quadro BGR e devolve os 21 pontos `(x, y, z)` normalizados e se é mão esquerda ou direita. Em vídeo usa o modo `VIDEO`, que rastreia a mão entre quadros. Também tem `imread`/`imwrite` (aceitam caminhos com acento no Windows) e `draw_hand`.

### `preprocessing.py`
As etapas de processamento de imagem aplicadas ao recorte da mão. `run_pipeline()` devolve as 9 etapas, que a interface mostra:

| # | Etapa | Função | O que faz |
|---|---|---|---|
| 1 | Recorte (ROI) | `classifier.square_roi` | Quadrado em torno da mão com 25% de margem |
| 2 | CLAHE | `apply_clahe` | Equalização adaptativa de histograma só no canal L (Lab), sem mexer nas cores |
| 3 | Histograma | `histogram_plot` | Histograma da luminância antes e depois do CLAHE |
| 4 | Suavização | `smooth` | Filtro gaussiano 5×5 para reduzir ruído antes da segmentação |
| 5 | Pele | `skin_mask` | Limiarização de cor: YCrCb fixo, HSV, combinação, ou **adaptativa** |
| 6 | Morfologia | `clean_mask` | Abertura, fechamento, maior componente conexo e preenchimento de buracos |
| 7 | Mão segmentada | `cv2.bitwise_and` | Máscara aplicada à imagem realçada |
| 8 | Bordas | `edges` | Detector de Canny |
| 9 | Normalizada | `normalize` | Redimensiona para 128×128 e estica as intensidades (min-max) |

A **segmentação adaptativa** mede a cor da pele da própria pessoa: pega os pixels dentro da palma (polígono dos landmarks 0, 1, 5, 9, 13, 17), calcula média e desvio padrão de Cr e Cb e usa `média ± 2,5·desvio` como faixa. Funciona para tons de pele e iluminações diferentes, ao contrário das faixas fixas. `hand_region` limita a máscara à região dos landmarks, para o fundo da mesma cor não entrar.

Todos os parâmetros ficam em `PreprocessConfig` e podem ser mudados ao vivo na aba de ajustes.

### `classifier.py`
Inferência, compartilhada entre treino e aplicação (garante a mesma entrada nos dois):

| Classe / função | Função |
|---|---|
| `normalize_landmarks()` | 21 pontos → 63 números: translada o punho para a origem e divide pelo tamanho médio da palma. Assim o vetor não depende da posição nem da distância da mão. |
| `square_roi()` | Recorte quadrado da mão com borda replicada quando sai da imagem. |
| `LandmarkClassifier` | MLP: `cv2.dnn.readNetFromONNX` + softmax. |
| `CNNClassifier` | CNN: monta o blob (RGB, 128×128, normalização do ImageNet) e roda no `cv2.dnn`. |
| `_load_net()` | Ativa o backend CUDA do `cv2.dnn` se o OpenCV tiver CUDA; senão usa CPU. |
| `TemporalSmoother` | Voto nos últimos 10 quadros: só confirma a letra se ela aparecer em ≥60% da janela com confiança média ≥0,5. Evita que a letra "pisque" durante a transição. |
| `ensemble()` | Média das probabilidades de modelos com as mesmas classes. |

### `words.py`
`WordBuilder` junta letras estáveis em texto: a letra entra depois de 12 quadros estável; para repetir a mesma letra, mexe-se a mão ou tira-se do quadro; sem mão por 1,5 s entra um espaço.

## 3. Caminho de um quadro

```
webcam (cv2.VideoCapture)
  → App._loop()
  → Recognizer.analyze()
      → HandLandmarks()            21 landmarks (ou nenhuma mão)
      → square_roi()               recorte da mão
      → run_pipeline()             9 etapas (exibidas)
      → LandmarkClassifier.predict(landmarks)   MLP no cv2.dnn
      → CNNClassifier.predict(recorte)          CNN no cv2.dnn
  → TemporalSmoother.update()      letra estável
  → WordBuilder.update()           palavra
  → App._render()                  desenha quadro, etapas, letra, top-3, palavra
```

As etapas de processamento de imagem servem para **visualização e análise**. A classificação usa os landmarks (MLP) e o recorte original (CNN), porque foi assim que os modelos foram treinados.

## 4. Treino (`training/`)

### Arquivos

| Arquivo | Função |
|---|---|
| `common.py` | Caminhos (`ROOT`, `DATA`, `MODELS`), semente, escolha de CPU/GPU, gravação do `.json` e dos relatórios (matriz de confusão, curvas). |
| `extract_landmarks.py` | Roda o MediaPipe em cada foto de `data/raw/<LETRA>/`, grava `data/landmarks.csv` (63 valores por mão) e os recortes em `data/crops/<split>/<LETRA>/`. Divide em treino/validação/teste (70/15/15); com 3 ou mais pessoas, divide por pessoa. |
| `train_mlp.py` | MLP 63 → 256 → 128 → 21 (ReLU + Dropout 0,3). Aumento de dados: espelhamento, rotação ±15°, escala ±10%, ruído. Para cedo após 30 épocas sem melhora. |
| `train_cnn.py` | MobileNetV2 pré-treinada no ImageNet, 128×128. Fase 1: só a última camada (3 épocas). Fase 2: rede inteira. Aumento: recorte aleatório, rotação, cor, tons de cinza, espelhamento. |
| `evaluate.py` | Avalia os modelos prontos num CSV/recortes de outro dataset (teste externo). |
| `benchmark.py` | Mede ms por quadro e FPS de cada modelo no `cv2.dnn` (CPU e CUDA). |
| `demo_webcam.py` | Demo em janela OpenCV, sem a GUI. Útil para testar um modelo novo. |

Os dois scripts de treino guardam o melhor modelo pela acurácia de validação, exportam para ONNX (opset 13) com o `.json` de classes e **avaliam o teste usando o `cv2.dnn`**, o mesmo caminho da aplicação.

### Passo a passo

```bash
pip install -r requirements-train.txt
# GPU (opcional): pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

python training/extract_landmarks.py   # data/raw → data/landmarks.csv + data/crops/
python training/train_mlp.py           # segundos na CPU
python training/train_cnn.py           # ~1 h na CPU, minutos na GPU
python training/benchmark.py
python src/main.py                     # a interface já usa os modelos novos
```

Os scripts gravam por cima de `models/mlp_landmarks.*` e `models/cnn_mobilenet.*`. Para testar sem substituir, use `--out models/outro_nome.onnx`. A interface carrega todos os `.onnx` da pasta e permite comparar.

### Dados

- **Treino:** fotos de [Gabriel Braga (Kaggle)](https://www.kaggle.com/datasets/gabrielbraga2536/libras-brazilian-sign-language) e de [Elisa Menendez](https://github.com/elisasmenendez/alfabeto-libras), 21 letras (detalhes em [`training/reports/README.md`](../training/reports/README.md)). O MLP também usa o dataset [LIBRAS CNN (Kaggle)](https://www.kaggle.com/datasets/allanpardinho/libras-cnn): para treinar com as três bases, junte `data/landmarks.csv` e `data/kaggle_run/landmarks.csv` num só CSV e passe-o em `--csv`.
- **Teste externo:** [Brazilian Sign Language Alphabet (Mendeley)](https://data.mendeley.com/datasets/k4gs3bmx5k/3), 15 letras. Nesse dataset, D, E, M e N estão no formato da ASL.
- O dataset fica fora do repositório (`data/` no `.gitignore`).

## 5. Técnicas × conteúdo da disciplina

| Técnica no projeto | Onde | Conteúdo da disciplina | Como explicar |
|---|---|---|---|
| Leitura de imagem e vídeo, webcam, desenho | `gui.py`, `detector.py` | OpenCV Python (aula 03/08) | `cv2.VideoCapture`, `imread`, `putText`, `rectangle` |
| Conversão entre espaços de cor (BGR, RGB, Lab, YCrCb, HSV) | `preprocessing.py`, `classifier.py` | Imagens coloridas (conteúdo 5) | Cada espaço separa uma informação: Lab separa luminância (L) da cor; YCrCb e HSV separam cor do brilho, o que facilita segmentar pele |
| Redimensionamento (`INTER_AREA`) | `classifier.py`, `preprocessing.py` | Amostragem e quantização (aula 02) | Reduzir a imagem é reamostrar; `INTER_AREA` evita aliasing ao diminuir |
| **CLAHE** e histograma | `apply_clahe`, `histogram_plot` | Histograma e realce (aula 03) | Equalização por histograma, mas em blocos (8×8) e com limite de contraste (clip 2,0), para não amplificar ruído. Aplicado só no L, para não distorcer a cor |
| **Filtro gaussiano** | `smooth` | Filtragem no domínio espacial (aula 05) | Convolução com núcleo gaussiano 5×5: passa-baixa que reduz ruído antes da limiarização |
| **Segmentação de pele** por limiarização | `skin_mask_*` | Segmentação por similaridade (aula 06) | Limiar em Cr/Cb (YCrCb) ou H/S/V. A adaptativa calcula o limiar pela estatística da palma |
| **Erosão, dilatação, abertura, fechamento** | `clean_mask`, `hand_region` | Vizinhança, ruído, erosão e dilatação (aula 04) | Abertura = erosão + dilatação (tira pontos soltos). Fechamento = dilatação + erosão (fecha buracos). Elemento estruturante elíptico 5×5 |
| Componentes conexos e preenchimento (flood fill) | `clean_mask` | Vizinhança e conectividade (aula 04) | Mantém só o maior componente (8-conectado) e preenche buracos internos a partir da borda |
| **Detector de Canny** | `edges` | Segmentação por descontinuidade (aulas 06 e 07) | Gradiente (Sobel) + supressão de não-máximos + limiarização por histerese (50/150) |
| Normalização min-max | `normalize` | Normalização (aula 06) | Estica as intensidades para 0–255 |
| Transformações geométricas | `normalize_landmarks`, aumento de dados | Operações e transformações geométricas (aula 04) | Translação (punho na origem), escala (tamanho da palma), rotação e espelhamento |
| Extração de características | `normalize_landmarks` | Extração de características (aula 07) | Os 21 landmarks normalizados (63 valores) são o vetor de características do MLP |
| Detecção da mão | `detector.py` | Detecção de objetos (aula 19/10) | MediaPipe: detector de palma + modelo de landmarks (redes neurais) |
| Rastreamento | `detector.py` (modo VIDEO), `TemporalSmoother` | Rastreamento de objetos (aula 26/10) | O MediaPipe rastreia a mão entre quadros; o voto temporal estabiliza a letra |
| **MLP e CNN** | `train_*.py`, `classifier.py` | Reconhecimento e classificação (aula 08) | Classificadores supervisionados; matriz de confusão e acurácia por letra |
| **Deep learning no OpenCV (ONNX + `cv2.dnn`, CUDA)** | `classifier.py` | Modelos de IA (aula 09/11: YOLO, SAM) e requisito do trabalho | Transfer learning da MobileNetV2; o modelo roda no `cv2.dnn`, com backend CUDA quando disponível |

### Conteúdos que o projeto não usa
Filtragem no domínio da frequência, wavelets, compressão, restauração, Hough, K-means e estereoscopia. O problema não exigia essas técnicas.

## 6. Perguntas prováveis

**Por que dois modelos?**
Para comparar duas abordagens: o MLP usa só a geometria da mão (21 pontos), a CNN usa a imagem. O MLP generaliza melhor (99,0% num dataset externo contra 79,6% da CNN) e é ~20 vezes mais rápido, por isso é o modelo principal.

**Por que a CNN acerta 99,7% no teste interno e só 79,6% no externo?**
No teste interno a divisão foi por imagem, então há fotos muito parecidas no treino e no teste (mesma pessoa, mesmo fundo). A CNN aprende também o fundo e a iluminação. No dataset externo isso muda e ela cai. O MLP não vê o fundo, só os pontos da mão.

**Se a classificação usa landmarks, para que servem os filtros?**
Eles mostram e isolam a mão (segmentação), servem para analisar a qualidade da entrada (contraste, iluminação, área segmentada) e o CLAHE pode ser aplicado antes da detecção para ajudar em cenas escuras (opção na aba de ajustes).

**Por que CLAHE e não equalização global?**
A equalização global usa um histograma só para a imagem inteira e pode estourar regiões claras. O CLAHE equaliza por blocos e limita o contraste, preservando detalhes locais e sem amplificar ruído.

**Por que YCrCb para pele?**
No YCrCb, o brilho fica em Y e a cor em Cr/Cb. A cor da pele ocupa uma faixa estreita de Cr/Cb mesmo com luz diferente, então basta limiarizar dois canais.

**Por que H, J, K, X, Z e Ç não são reconhecidos?**
São letras com movimento. Um quadro isolado não basta; seria preciso classificar a trajetória da mão ao longo do tempo.

**Usa CUDA?**
O treino usa CUDA pelo PyTorch se houver GPU. Na inferência, o `cv2.dnn` ativa o backend CUDA se o OpenCV for compilado com CUDA (o do `pip` não é); sem ele, roda na CPU, que já é rápida o bastante (MLP < 0,5 ms, CNN 9,3 ms).

**Por que o MLP foi treinado com mais de um dataset?**
Com só as fotos de Gabriel e Elisa, o MLP confundia muito o O com o E e o D em mãos de outras pessoas: no dataset LIBRAS CNN acertava só 53% dos O (153 de 290). Havia 2,7 vezes mais exemplos de E que de O no treino, porque o reforço de Elisa incluiu o E e não o O. Juntando o LIBRAS CNN (~45 mil mãos de outras pessoas), o O passou de 80% para 99% no teste externo do Mendeley, e a média das 11 letras de lá foi de 96,2% para 99,0%.
