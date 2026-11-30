# Teste 2 do MLP com reforço

Os dois testes usam as mesmas 3.394 mãos detectadas em 4.250 fotos da base de Gabriel Braga. O teste 1 usa o MLP original. O teste 2 usa o MLP cuja última camada foi ajustada com exemplos do treino original e 998 fotos adicionais das letras D, E, N, Q e T.

| Resultado | Teste 1 | Teste 2 |
|---|---:|---:|
| Letras corretas | 2.641 | 2.941 |
| Acerto entre as 3.394 detecções | 77,81% | 86,65% |
| Acerto sobre as 4.250 fotos | 62,14% | 69,20% |

O ganho foi de 300 acertos (8,84 pontos percentuais entre as detecções). O arquivo comparacao_por_letra.csv detalha ganhos e perdas nas 21 letras. O PNG mostra a matriz do teste 2. Na pasta acima está a matriz do teste 1. Em ambas, a linha indica a letra real e a coluna indica a previsão.

As fotos de Gabriel ficaram fora do ajuste dos pesos. Os erros do teste 1 orientaram a escolha das letras reforçadas. A melhora mede o desempenho nessa base.
