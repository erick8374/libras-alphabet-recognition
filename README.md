# 🤟 Reconhecimento do Alfabeto em Libras

Trabalho prático de **CCC309 – Processamento de Imagens e Visão Computacional** (UPF, 2026/2), Prof. Dr. Rafael Rieder.

**Equipe:** Érick L. de Paula · Ana V. R. Vagner · Pedro K. dos Santos

📹 **Vídeo demonstrativo:** [_\[link do vídeo\]_](https://youtu.be/kT9wzr4fGkA)

---

## Sobre

Aplicação com interface gráfica que reconhece em tempo real as letras estáticas do alfabeto manual da Língua Brasileira de Sinais (Libras) e junta as letras em palavras (soletração), com histórico e leitura em voz. A entrada pode ser webcam, imagem, vídeo ou uma pasta de imagens.

- **Libras**, que tem muito menos material público que a ASL.
- **Etapas do processamento de imagem visíveis e ajustáveis** na interface.
- **Dois modelos comparados lado a lado:** MLP sobre os 21 pontos da mão e CNN (MobileNetV2) sobre o recorte, ambos em ONNX executados pelo **`cv2.dnn`** do OpenCV (CUDA opcional).

## Como executar

```bash
git clone https://github.com/erick8374/libras-alphabet-recognition.git
cd libras-alphabet-recognition
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python src/main.py                     # abre a interface
python src/main.py --source 0          # já abre a webcam 0
python src/main.py --source foto.jpg   # ou um vídeo, ou uma pasta
```

Requer Python 3.10–3.12. Na primeira execução, o MediaPipe baixa o `hand_landmarker.task` (~8 MB) para `models/`, então é preciso internet.

**Atalhos:** `espaço` espaço · `Backspace` apaga · `Del` limpa · `P` pausa · `F` fala o texto · `Ctrl+O` abre imagem · `Ctrl+S` salva o quadro.

## Pipeline

```
Entrada (webcam / imagem / vídeo / pasta)
 → MediaPipe Hands: detecção da mão e 21 landmarks
 → Recorte quadrado da mão (ROI)
 → Processamento de imagem (exibido na interface):
     CLAHE + histograma → filtro gaussiano → segmentação de pele (YCrCb / HSV / adaptativa)
     → morfologia → mão segmentada → bordas (Canny) → normalização
 → Classificação no cv2.dnn: MLP (landmarks) e CNN (recorte)
 → Voto nos últimos 10 quadros → letra estável → palavra → voz
```

## Resultados

| Modelo | Teste interno¹ | Teste externo² | Inferência no `cv2.dnn` (CPU) |
|---|---:|---:|---:|
| MLP (landmarks) | 97,3% | **99,0%** | < 0,5 ms (> 2.000 FPS) |
| CNN MobileNetV2 (recorte) | 99,7% | 79,6% | 9,3 ms (~107 FPS) |

¹ 670 mãos separadas do treino (fotos de Gabriel Braga e Elisa, 21 letras, divisão por imagem).
² 2.671 mãos de outro dataset ([Mendeley](https://data.mendeley.com/datasets/k4gs3bmx5k/3)), nunca vistas no treino, nas 11 letras que estão no formato da Libras (lá, D, E, M e N seguem a ASL).

O MLP foi treinado com as fotos de Gabriel e Elisa mais o dataset [LIBRAS CNN](https://www.kaggle.com/datasets/allanpardinho/libras-cnn) (~50 mil fotos no total). A CNN, só com as de Gabriel e Elisa.

O MLP generaliza melhor porque vê só a geometria da mão. A CNN depende da aparência (fundo, luz, tom de pele) e cai mais fora do dataset de treino. Por isso o MLP é o modelo principal da interface. Matrizes de confusão em [`training/reports/`](training/reports/).

## Limitações

- Só letras estáticas (21): **A B C D E F G I L M N O P Q R S T U V W Y**. As letras com movimento (**H, J, K, X, Z, Ç**) ficam fora do classificador.
- As confusões mais comuns são entre letras de forma parecida (F/T, S/A, E/S), principalmente com a mão de lado ou mal iluminada.

## Documentação

- [`docs/MANUAL.md`](docs/MANUAL.md): função de cada arquivo, como treinar os modelos e o mapeamento das técnicas com o conteúdo da disciplina.
- [`training/reports/README.md`](training/reports/README.md): datasets usados e reprodução dos testes.

## Referências

- OpenCV: https://docs.opencv.org/ · módulo DNN: https://docs.opencv.org/5.0/tutorials/dnn/table_of_content_dnn.html
- MediaPipe Hands: https://developers.google.com/mediapipe
- LearnOpenCV: https://learnopencv.com/
