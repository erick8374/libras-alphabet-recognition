# Treino dos modelos

Responsável: **Érick**. Tudo aqui roda fora da aplicação. A aplicação usa só os
arquivos `.onnx` + `.json` gerados em `models/` e o módulo `src/classifier.py`.

```
data/raw/<LETRA>/<pessoa>/*.jpg     (dataset coletado, fora do git)
        │
        ▼  extract_landmarks.py   (MediaPipe: landmarks + recorte da mão + divisão treino/val/teste)
        ├── data/landmarks.csv ───────▶ train_mlp.py ──▶ models/mlp_landmarks.onnx (+ .json)
        └── data/crops/<split>/<LETRA>/ ─▶ train_cnn.py ──▶ models/cnn_mobilenet.onnx (+ .json)
                                                              │
                                     benchmark.py ◀───────────┘  (FPS no cv2.dnn, CPU/CUDA)
```

## 1. Ambiente

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements-train.txt
```

O `pip install` acima instala o PyTorch para CPU. Para treinar a CNN na GPU
(GTX 1050, CUDA), instale a versão com CUDA indicada em
<https://pytorch.org/get-started/locally/>, por exemplo:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available())"   # deve imprimir True
```

## 2. Formato do dataset (combinado com o Pedro)

```
data/raw/
├── A/
│   ├── pedro/   img001.jpg ...
│   ├── ana/     ...
│   └── erick/   ...
├── B/
└── ...
```

- Uma pasta por letra (o nome da pasta vira o rótulo).
- Subpastas por pessoa são opcionais, mas recomendadas: com 3 ou mais pessoas,
  a divisão treino/validação/teste é feita **por pessoa**, então a acurácia
  reportada vale para alguém que o modelo nunca viu.
- Variar mão (direita/esquerda), fundo, iluminação, distância e ângulo.
- Meta: pelo menos ~150 imagens por letra, de pelo menos 3 pessoas.
- Letras estáticas: A B C D E F G I L M N O P Q R S T U V W Y. As letras com
  movimento (H, J, K, X, Z, Ç) ficam fora do classificador estático.

## 2b. Datasets públicos (para testar enquanto o nosso não fica pronto)

| Dataset | Letras | Imagens | Observações |
|---|---|---|---|
| [LIBRAS CNN (Kaggle, allanpardinho/libras-cnn)](https://www.kaggle.com/datasets/allanpardinho/libras-cnn) | 21 estáticas | 46.262 (64×64) | Sinais de Libras corretos, várias pessoas. O teste oficial tem quadros quase iguais aos do treino. **Usado para treinar.** |
| [Brazilian Sign Language Alphabet (Mendeley)](https://data.mendeley.com/datasets/k4gs3bmx5k/3) | 15 | 4.411 (200×200) | Derivado de um dataset de ASL: **D, E, M e N estão no formato da ASL**, não da Libras. Útil só como teste externo das outras 11 letras. |

```bash
pip install kagglehub
python -c "import kagglehub; print(kagglehub.dataset_download('allanpardinho/libras-cnn'))"
# reorganize para data/raw_kaggle/<LETRA>/<train|test>/*.png e rode extract_landmarks.py
```

Para medir a generalização, treine num dataset e avalie em outro com
`evaluate.py` (veja o cabeçalho do script).

## 3. Passo a passo

```bash
python training/extract_landmarks.py   # gera data/landmarks.csv e data/crops/
python training/train_mlp.py           # segundos, CPU basta
python training/train_cnn.py           # minutos na GPU; use --cpu para forçar CPU
python training/benchmark.py           # tempo de inferência no cv2.dnn
python training/demo_webcam.py         # teste ao vivo com a webcam (ou --source video.mp4 / foto.jpg)
```

Na demo: `m` troca o modelo (ambos / MLP / CNN), `espaço` insere espaço,
`backspace` apaga, `c` limpa e `q` sai. Uma letra entra na palavra depois de
ficar estável por ~12 quadros; para repetir a mesma letra, mexa a mão ou tire-a
do quadro; sem mão por 1,5 s, entra um espaço.

Cada script de treino:

1. treina em PyTorch, guardando o melhor modelo pela acurácia de validação;
2. exporta para ONNX (opset 13, lote dinâmico) e grava o `.json` com as classes
   e os parâmetros de entrada;
3. **avalia no conjunto de teste usando `cv2.dnn`**, o mesmo caminho da
   aplicação, e grava em `training/reports/` a matriz de confusão (PNG), as
   curvas de treino e o relatório por classe (JSON).

## 4. Modelos

| Modelo | Entrada | Arquitetura | Aumento de dados |
|---|---|---|---|
| `mlp_landmarks` | 21 landmarks → 63 valores (origem no punho, escala da palma) | 63 → 256 → 128 → N, ReLU + Dropout | espelhamento, rotação ±15°, escala, ruído |
| `cnn_mobilenet` | recorte quadrado da mão, 128×128 RGB | MobileNetV2 pré-treinada no ImageNet, ajuste fino em 2 fases | recorte aleatório, rotação, cor, espelhamento |

O espelhamento horizontal faz o modelo funcionar com a mão direita e com a
esquerda. Use `--no-mirror` se isso confundir alguma letra.

## 5. Uso na aplicação (para a Ana)

```python
from classifier import LandmarkClassifier, CNNClassifier, TemporalSmoother, square_roi

mlp = LandmarkClassifier("models/mlp_landmarks.onnx")
cnn = CNNClassifier("models/cnn_mobilenet.onnx", use_cuda=True)   # cai para CPU se não houver CUDA
suave = TemporalSmoother(window=10)

# landmarks: 21 pontos do MediaPipe (x, y normalizados em 0..1, z), lista ou array (21, 3)
letra, conf, probs = mlp.predict(landmarks)
roi = square_roi(frame_bgr, landmarks)          # mesmo recorte usado no treino
letra_cnn, conf_cnn, _ = cnn.predict(roi)

letra_estavel, conf_media = suave.update(letra, conf)   # None enquanto a mão está em transição
print(mlp.device, mlp.last_inference_ms)                # "CPU"/"CUDA" e tempo da última inferência
```

`landmarks` também pode ser `results.multi_hand_landmarks[0].landmark`
convertido com `[[p.x, p.y, p.z] for p in ...]`.

## Sobre CUDA

- **Treino:** usa CUDA automaticamente se o PyTorch instalado tiver suporte.
- **Inferência:** o `opencv-python` do pip não vem com CUDA. Com um OpenCV
  compilado com CUDA, `use_cuda=True` ativa `DNN_BACKEND_CUDA`; sem ele, o
  classificador usa a CPU automaticamente (`clf.device` informa qual está em uso).
