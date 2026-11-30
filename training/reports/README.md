# Imagens do alfabeto manual de Libras

A primeira coleta reúne 4.250 fotos da versão 1 do conjunto *Libras - Brazilian Sign Language*, publicado por Gabriel Braga no Kaggle. O projeto selecionou as pastas correspondentes às 21 letras estáticas do classificador e preservou os rótulos, os nomes e o conteúdo dos JPEGs originais. [Base de Gabriel Braga no Kaggle](https://www.kaggle.com/datasets/gabrielbraga2536/libras-brazilian-sign-language)

O autor indica a licença “Database: Open Database, Contents: Database Contents” no Kaggle. [Licença da base](https://opendatacommons.org/licenses/odbl/1-0/) · [Licença dos conteúdos](https://opendatacommons.org/licenses/dbcl/1-0/)

## Ampliação com imagens de Elisa

Acrescentamos 998 fotos das cinco letras com menor acerto no primeiro teste. Elas estão diretamente nas pastas de cada letra, com o prefixo `elisa_`. O repositório consultado não informa licença explícita para redistribuição. [Fonte das imagens de Elisa](https://github.com/elisasmenendez/alfabeto-libras/tree/683603c186171a54d6f50e8929700b619b17dc98/Dataset)

| Letras | Gabriel por letra | Elisa por letra | Total por letra |
|---|---:|---:|---:|
| D, E, Q | 200 | 200 | 400 |
| N, T | 200 | 199 | 399 |
| R | 250 | 0 | 250 |
| A, B, C, F, G, I, L, M, O, P, S, U, V, W, Y | 200 | 0 | 200 |
| **Acervo completo** | **4.250** | **998** | **5.248** |

## Organização e origem

Cada pasta de letra em `data/raw/` corresponde a uma letra. Os arquivos em `data/raw/` chamados `manifesto_gabrielbraga.csv` e `manifesto_elisa.csv` identificam a fonte de cada foto, o arquivo de origem, o caminho relativo a `data/raw/` e o SHA-256 do JPEG.

## Reprodução dos testes 1 e 2

Os dois testes usaram as mesmas 3.394 mãos detectadas nas 4.250 fotos de Gabriel. Para reproduzi-los, use o CSV já salvo em `data/raw/landmarks_gabriel.csv`. Uma nova extração sobre toda a pasta `raw/` inclui também as fotos de Elisa usadas no ajuste do segundo modelo. Para novos experimentos com o acervo completo, salve os resultados da extração em outra pasta e separe treino e avaliação por origem ou participante.


Os dois comandos de avaliação leem de `data/raw` o CSV de landmarks e os arquivos ONNX e JSON dos modelos. Execute-os a partir da raiz do projeto. Os relatórios desta execução ficam em `training/reports/reproducao/`.

### Preparar o terminal

No VS Code, abra um terminal do tipo **Prompt de Comando (CMD)**. Os comandos abaixo usam a pasta do projeto no computador da equipe. Se estiver em outro computador, ajuste o caminho da primeira linha.

```cmd
cd /d "C:\Users\pedro\Documents\Faculdade\VisaoComputacional\libras-alphabet-recognition"
call .venv\Scripts\activate.bat
set "LANDMARKS=data\raw\landmarks_gabriel.csv"
```

O ambiente usado na avaliação contém as dependências de `requirements.txt`, além de `scikit-learn` (importado como `sklearn`) e `matplotlib`. Em uma instalação nova, com a `.venv` ativa, execute `python -m pip install -r requirements.txt scikit-learn matplotlib`.

### Teste 1 — MLP original

```cmd
python training\evaluate.py --csv "%LANDMARKS%" --mlp data\raw\mlp_landmarks.onnx --name gabriel --out training\reports\reproducao\teste-1
```

Na execução de referência, o terminal mostrou `Resumo: MLP: 77.8%` (2.641 acertos em 3.394 detecções).

### Teste 2 — MLP ajustado com o reforço de Elisa

Execute no mesmo terminal. O CSV de entrada é o mesmo usado no teste 1.

```cmd
python training\evaluate.py --csv "%LANDMARKS%" --mlp data\raw\mlp_reforco.onnx --name teste_2 --out training\reports\reproducao\teste-2
```

O resultado de referência foi `Resumo: MLP: 86.7%` (2.941 acertos em 3.394 detecções). Cada execução grava o relatório JSON e a matriz de confusão PNG na pasta indicada por `--out`. Para abrir os dois gráficos no Windows, execute:

```cmd
start "" "training\reports\reproducao\teste-1\mlp_landmarks_gabriel_confusion.png"
start "" "training\reports\reproducao\teste-2\mlp_landmarks_teste_2_confusion.png"
```

Os resultados registrados pelo grupo estão em `training/reports/teste-1` e `training/reports/teste-2`. A tabela `training/reports/teste-2/comparacao_por_letra.csv` reúne os resultados por letra.

### Opcional — refazer a extração das imagens

Na primeira execução, `data/raw` continha apenas as 4.250 fotos de Gabriel. Para reproduzir hoje essa seleção, use uma pasta auxiliar nova ou vazia. O comando abaixo copia as imagens por letra e exclui da cópia os arquivos com o prefixo `elisa_`.

```cmd
robocopy data\raw training\reports\reproducao\raw_gabriel *.jpg /S /XF elisa_*.jpg
python training\extract_landmarks.py --raw training\reports\reproducao\raw_gabriel --csv training\reports\reproducao\landmarks_gabriel.csv --crops training\reports\reproducao\recortes_gabriel --val 0 --test 0
```

Confira se o extrator encontrou **4.250 imagens**. A execução original aproveitou 3.394 delas. Para avaliar com essa nova extração, altere a variável abaixo no mesmo terminal e repita os comandos dos testes 1 e 2.

```cmd
set "LANDMARKS=training\reports\reproducao\landmarks_gabriel.csv"
```
