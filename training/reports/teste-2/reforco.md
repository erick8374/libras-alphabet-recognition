# Reforço de imagens para o MLP de Libras

Selecionamos as cinco letras com acerto abaixo de 50% entre as mãos detectadas na avaliação externa de Gabriel Braga. As fotos adicionais vêm das pastas Dataset/D-samples.zip, N-samples.zip, E-samples.zip, T-samples.zip e Q-samples.zip do repositório de elisasmenendez. Os rótulos seguem a fonte. [Acervo e revisão utilizados](https://github.com/elisasmenendez/alfabeto-libras/tree/683603c186171a54d6f50e8929700b619b17dc98/Dataset)

Há 998 JPEGs nas pastas data/raw/D, data/raw/N, data/raw/E, data/raw/T e data/raw/Q, diretamente sob cada letra. A seleção verificou leitura e detecção de mão e comparou dimensões e pixels RGB com as bases do treino original e de Gabriel e com as fotos já aceitas. Duas imagens duplicadas foram descartadas. Cada arquivo pode ser rastreado pelo data/raw/manifesto_elisa.csv. Há fotos de uma mesma sequência. A página consultada não informou licença explícita das imagens.

## Revisão dos erros

O painel comparacao-visual.png mostra duas amostras por letra e por fonte. Os exemplos centrais são previsões incorretas reproduzidas com o MLP original. Em D, a vista da mão nos exemplos de Gabriel torna mais visível o círculo entre os dedos. Em T, a posição relativa do polegar e dos demais dedos varia com o ângulo e a iluminação. Em N, E e Q, mudam o enquadramento e a vista dos dedos. Estas observações visuais não demonstram erro de anotação ou uma causa única para os erros. [Base original de treino](https://www.kaggle.com/datasets/allanpardinho/libras-cnn) · [Base de avaliação](https://www.kaggle.com/datasets/gabrielbraga2536/libras-brazilian-sign-language)

## Experimento

Partimos do MLP ONNX do projeto. Ajustamos a última camada com os 998 exemplos novos e 2.078 exemplos detectados de uma amostra aleatória de 100 fotos de treino por letra da base LIBRAS CNN (semente 174). Usamos os landmarks normalizados do projeto, espelhamento horizontal, peso total igual por classe e entropia cruzada com penalização quadrática do desvio em relação aos pesos originais (coeficiente 0,002). As camadas anteriores ficaram fixas.

A comparação usou as mesmas 3.394 detecções das 4.250 fotos de Gabriel. O lote de Gabriel orientou a escolha das letras e ficou fora do ajuste de pesos. Esta é uma comparação exploratória. Uma avaliação final com novos participantes permitirá medir a generalização.

| Letra | Fotos novas | Acertos antes | Acertos depois | Mãos avaliadas |
|---|---:|---:|---:|---:|
| D | 200 | 3 | 187 | 189 |
| N | 199 | 8 | 26 | 96 |
| E | 200 | 42 | 100 | 168 |
| T | 199 | 50 | 50 | 177 |
| Q | 200 | 39 | 99 | 103 |

Nas 21 letras, a acurácia entre as detecções passou de 77,8% para 86,7%. Em F, os acertos caíram de 174 para 156 em 189 fotos. Os resultados das 21 letras estão em comparacao_por_letra.csv.

Para experimentar a variante na webcam a partir da raiz do projeto, com a venv ativa:

    python training/demo_webcam.py --mlp data/raw/mlp_reforco.onnx
