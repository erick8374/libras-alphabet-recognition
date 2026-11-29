# Primeiro teste do reconhecimento das letras de Libras

Avaliação do MLP original de 21 letras, antes do reforço com novas imagens. A equipe avaliou o classificador usando fotos de outra fonte. [Base de Gabriel Braga](https://www.kaggle.com/datasets/gabrielbraga2536/libras-brazilian-sign-language)

| Etapa | Resultado |
|---|---:|
| Fotos avaliadas | 4.250 |
| Fotos com mão detectada | 3.394 de 4.250 (79,9%) |
| Letras corretas entre as fotos com detecção | 2.641 de 3.394 (77,8%) |
| Fotos com detecção e classificação corretas no conjunto inteiro | 2.641 de 4.250 (62,1%) |

## O que a matriz mostra

Cada linha representa a letra real e cada coluna, a previsão. A diagonal contém os acertos. O erro mais frequente ocorreu em T, com 125 previsões de F em 177 fotos detectadas. Das 189 fotos detectadas de D, o modelo acertou 3 e classificou 104 como C e 79 como O.

Abra o PNG para apresentar a matriz. O CSV reúne as contagens por letra e o JSON preserva o relatório original gerado pelo avaliador.
