# Desafio Técnico FGV IBRE — busca semântica e classificação de notícias

Solução do desafio de estágio em Ciência de Dados do FGV IBRE. A partir de 63 notícias econômicas fictícias, o projeto limpa os textos, gera embeddings, faz uma busca semântica e treina um classificador de temas.

## Como rodar

Testado em Python 3.12.

```bash
git clone https://github.com/ThalisAFalqueto/desafio-ibre.git
cd desafio-ibre
python3 -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\activate
```

Depois:
```bash
pip install -r requirements.txt
python src/etapa1_limpeza.py
python src/etapa2_embeddings.py
python src/etapa3_busca.py
python src/etapa4_classificacao.py
```

As etapas dependem umas das outras e precisam rodar nessa ordem. Na primeira vez, a etapa 2 baixa o modelo do Hugging Face. Para buscar uma consulta qualquer:

```bash
python src/etapa3_busca.py "inflação de alimentos"
```

## Estrutura

```
dados/
  noticias_brutas.json        dados originais do desafio
  noticias_limpas.json        gerado na etapa 1
  embeddings.npy              gerado na etapa 2 (60 x 384)
notebooks/
  01_exploracao.ipynb         exploração dos dados brutos
src/
  etapa1_limpeza.py
  etapa2_embeddings.py
  etapa3_busca.py
  etapa4_classificacao.py
resultados/
  busca.md                    saída das queries da etapa 3
  classificacao.md            métricas, erros e previsões da etapa 4
  previsoes.csv               id, categoria_prevista
```

## Etapa 1 — Limpeza

### O que encontrei nos dados

Os textos vêm com HTML, tags, acentos codificados (`&ccedil;`, `&#231;`), espaços repetidos e comentários. Em 11 notícias também tem alguns pedaços de JavaScript.

Tem bastante coisa que não é notícia, como "Fonte: ...", "Compartilhe: Facebook | X | ...", "Todos os direitos reservados", "Assine a newsletter", "Publicidade" e links de "Leia também".

Também há dois pares de notícias duplicadas, em que uma das cópias tem a fonte "Replicado de ...", e a notícia 47 ("Nota curta"), cujo texto é só "Dólar." e a fonte é "Desconhecida". As categorias estão equilibradas (8 ou 9 por tema, 13 sem tema) e a fonte não indica a categoria: as três fontes principais aparecem em todos os temas.

### Decisões

- Remover `<script>` e comentários junto com o conteúdo (que costuma ser só código), antes de tirar as tags.
- Quebrar o texto em parágrafos, tirar as tags, converter as entidades (`html.unescape`) e normalizar os espaços.
- Descartar um parágrafo só quando ele **inteiro** bate com um padrão de lixo, para nunca cortar um pedaço de notícia (já que as notícias são curtas). Os padrões são os que apareceram na exploração.
- Não passar para minúsculas nem tirar acentos ou stopwords (palavras com muita repetição) nessa etapa: o modelo de embeddings foi treinado com texto natural. Esse tipo de tratamento, quando necessário, fica para o TF-IDF.
- Duplicatas: depois de limpos, os textos das notícias 9 e 52, e 32 e 55, ficaram idênticos. Fiquei com a original e descartei a cópia "Replicado de".
- A notícia 47 foi descartada (menos de 5 palavras). Ela não tem conteúdo para buscar nem para classificar, então não aparece nas previsões.
- No fim, o script confere que não sobrou `<`, `&nbsp`, "Leia também" nem "dataLayer" em nenhum texto.

Resultado: 63 notícias entram, 60 saem (48 com categoria e 12 sem), em `dados/noticias_limpas.json`.

## Etapa 2 — Embeddings

Usei o `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`:

- é multilíngue, então funciona com português;
- foi treinado com paráfrases, ou seja, para aproximar frases que dizem a mesma coisa com palavras diferentes, que é o que uma busca semântica precisa;
- é pequeno e roda em CPU em poucos segundos, sem API nem chave.

Cada notícia vira um vetor de 384 números a partir de título + texto limpo (o título resume bem o assunto). Os vetores são normalizados, então o produto escalar entre dois deles já é a similaridade de cosseno.

O modelo lê no máximo 128 tokens. Só a notícia 15 passa disso (137 tokens) e perde o final da última frase. O script avisa quantas notícias foram cortadas.

## Etapa 3 — Busca semântica

A consulta vira vetor com o mesmo modelo, o script calcula o cosseno com as 60 notícias e devolve as 3 maiores. Resultados completos em `resultados/busca.md`.

**"déficit fiscal e endividamento do governo"**

| score | id | título |
|---|---|---|
| 0.777 | 1 | Despesa com juros da dívida pública chega a 6,2% do PIB em doze meses |
| 0.758 | 40 | Governo central tem déficit primário de R$ 18,4 bilhões em maio |
| 0.738 | 60 | Dívida bruta do governo geral sobe para 78,1% do PIB |

As três são relevantes, incluindo uma notícia que não tem categoria.

**"queda da atividade industrial"**

| score | id | título |
|---|---|---|
| 0.713 | 63 | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged |
| 0.605 | 48 | Produção industrial recua 0,9% em abril e interrompe sequência de altas |
| 0.564 | 41 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra |

A mais relevante (produção industrial recua) ficou em 2º. A 1ª fala de indústria e de queda, mas é de emprego. A 3ª, sobre custo da construção, não tem relação, e o score já cai bastante.

**"valorização do dólar e impacto nas exportações"**

| score | id | título |
|---|---|---|
| 0.596 | 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior |
| 0.551 | 6 | Real tem a maior desvalorização entre moedas emergentes em 2024 |
| 0.545 | 38 | Importações de bens de capital caem 5% e refletem juros elevados |

O modelo priorizou a parte do dólar, e as notícias sobre exportação (balança comercial, petróleo, carne) ficaram fora do top 3. Uma consulta com dois assuntos vira um vetor "no meio" dos dois, e o top 3 pode acabar cobrindo só um deles.

**Query própria: "comida mais cara no supermercado"**

| score | id | título |
|---|---|---|
| 0.522 | 4 | Vendas no varejo avançam 0,7% em julho com impulso do comércio de supermercados |
| 0.519 | 42 | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor |
| 0.513 | 51 | IPC-S acelera na segunda quadrissemana de julho com alta dos alimentos in natura |

Escolhi essa consulta porque nenhuma notícia tem as palavras "comida" ou "cara". O modelo achou duas notícias de preço de alimentos mesmo assim, o que uma busca por palavras não faria. Mas a 1ª colocada é a única notícia que tem a palavra "supermercado", e ela fala de vendas, não de preço. Os três scores estão praticamente empatados, sinal de que o modelo não tem certeza.

### Avaliação com número

Não existe gabarito de relevância, então usei a categoria como referência: cada notícia com categoria vira uma consulta e conto quantos dos 3 vizinhos mais próximos têm a mesma categoria. Deu **61,8%**, contra uns 15% no acaso (cada notícia tem 7 da mesma categoria entre as outras 47). Ter a mesma categoria não garante que a notícia seja relevante, mas dá uma medida reproduzível.

Rodando a mesma avaliação com o texto bruto, sem a etapa 1, o número também dá 61,8%. Para os embeddings a limpeza fez pouca diferença: uma linha de lixo num texto inteiro mexe pouco no vetor. Na etapa 4, com TF-IDF, a história é outra.

## Etapa 4 — Classificação de temas

### Como avaliei

São 48 notícias com categoria, 8 em cada uma das 6. Com tão poucos dados, um único split treino/teste daria uns 12 exemplos de teste, e cada erro mudaria a acurácia em 8 pontos. Por isso usei validação cruzada estratificada com 4 partes (mesma proporção de categorias em cada parte), repetida 10 vezes com embaralhamentos diferentes, e reporto média e desvio padrão.

O modelo é uma regressão logística com os parâmetros padrão do scikit-learn sobre TF-IDF (`sublinear_tf=True`, `max_df=0.5` para ignorar palavras que aparecem em mais da metade das notícias). Não ajustei hiperparâmetros: com 48 exemplos, ajustar olhando a validação deixaria o resultado otimista.

### Resultados

| Modelo | Acurácia | F1-macro |
|---|---|---|
| Baseline: chuta sempre a mesma categoria | 16,7% ± 0,0% | 4,8% ± 0,0% |
| Baseline: sorteia a categoria | 12,9% ± 9,3% | 12,4% ± 9,2% |
| **TF-IDF + regressão logística (modelo escolhido)** | **80,0% ± 10,5%** | **78,1% ± 11,2%** |
| TF-IDF + regressão logística, texto bruto (sem a etapa 1) | 68,5% ± 13,0% | 65,8% ± 13,3% |
| Embeddings da etapa 2 + regressão logística (bônus) | 83,5% ± 7,6% | 81,4% ± 9,1% |

- O modelo fica muito acima dos baselines.
- Aqui a limpeza fez diferença: com o texto bruto a acurácia cai uns 11 pontos. Provavelmente porque no TF-IDF cada palavra vira uma coluna, e aí restos de HTML, os "Leia também", os nomes de fonte e o JavaScript entram como se fossem conteúdo.
- O bônus com embeddings ficou um pouco acima, mas a diferença (3,5 pontos) é menor que o desvio padrão. Com esses dados não dá para dizer que ele é melhor. Mantive o TF-IDF como modelo principal porque é o que o desafio pede e porque dá para ver quais palavras pesam em cada categoria.

### Onde o modelo erra

Numa rodada de validação cruzada (cada notícia prevista por um modelo que não a viu), foram 10 erros em 48. O relatório completo, com a matriz de confusão, está em `resultados/classificacao.md`.

A categoria mais difícil é **Atividade Econômica**: só 3 das 8 foram acertadas. Ela é a mais ampla e mistura assuntos de outras categorias. "Produção industrial recua" e "Confiança da indústria sobe" foram para Inflação, "Taxa de investimento" foi para Mercado de Trabalho e "IBC-Br" foi para Política Monetária. Os outros erros também são de fronteira entre temas: "Real tem a maior desvalorização" (Câmbio) foi para Política Monetária, e "Reajustes salariais superam a inflação" (Mercado de Trabalho) foi para Inflação.

As palavras com mais peso em cada categoria fazem sentido (Contas Públicas: primário, governo, déficit, arrecadação; Política Monetária: selic, copom, expectativas). Mas aparecem também "us" (de "US$"), "10" e "50" (da Selic em 10,50%) e "dos", que é uma stopword que o `max_df` não pegou.

### Previsões e o quanto confio nelas

As 12 previsões estão em `resultados/previsoes.csv`. A notícia 47 não tem previsão porque foi descartada na limpeza.

| id | título | prevista | prob. | 2ª opção | prob. |
|---|---|---|---|---|---|
| 4 | Vendas no varejo avançam 0,7% em julho com impulso do comércio de supermercados | Atividade Econômica | 20% | Setor Externo e Câmbio | 18% |
| 16 | Juros futuros sobem após fala de dirigente do Banco Central | Política Monetária | 30% | Contas Públicas | 15% |
| 22 | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior | Setor Externo e Câmbio | 22% | Mercado de Trabalho | 16% |
| 27 | Tesouro capta R$ 31 bilhões em leilão de títulos públicos com alta nas taxas | Contas Públicas | 24% | Inflação | 16% |
| 29 | Número de trabalhadores por aplicativo passa de 1,7 milhão, aponta IBGE | Mercado de Trabalho | 25% | Atividade Econômica | 16% |
| 31 | Confiança do comércio cai pelo segundo mês seguido, aponta sondagem | Inflação | 20% | Atividade Econômica | 20% |
| 33 | Taxa de desocupação cai para 6,6% no trimestre encerrado em abril | Mercado de Trabalho | 26% | Atividade Econômica | 20% |
| 37 | Fed mantém juros nos EUA e Copom avalia impacto sobre a política monetária brasileira | Política Monetária | 30% | Setor Externo e Câmbio | 16% |
| 41 | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra | Inflação | 24% | Mercado de Trabalho | 17% |
| 42 | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor | Inflação | 24% | Setor Externo e Câmbio | 16% |
| 60 | Dívida bruta do governo geral sobe para 78,1% do PIB | Contas Públicas | 24% | Atividade Econômica | 19% |
| 61 | Banco Central faz leilão de linha de US$ 2 bilhões para conter volatilidade do câmbio | Setor Externo e Câmbio | 23% | Política Monetária | 20% |

Lendo as 12 notícias, concordo com 11. A que parece errada é a 31: "Confiança do comércio cai" foi para Inflação, mas uma notícia parecida com categoria, "Confiança da indústria sobe" (id 19), é de Atividade Econômica e também foi classificada como Inflação na validação. As sondagens de confiança confundem o modelo, e nessa previsão as duas primeiras opções estão empatadas em 20%.

Confio mais ou menos nessas previsões. Na validação o modelo acertou umas 8 em cada 10, então é bem possível que duas ou três das 12 estejam erradas, mesmo que lendo só a 31 me pareça errada. O modelo dá probabilidade baixa para todas, entre 20% e 30%, então o número em si não diz muito. O que ajuda mais é olhar a distância entre a 1ª e a 2ª opção: na 16 e na 37 a diferença é grande, e nelas eu confio mais; na 4, na 31 e na 61 as duas ficam quase empatadas, e nelas eu confio menos.

## Avaliação crítica

**O que funcionou**
- A limpeza: deixou os textos legíveis, juntou as duplicatas e melhorou o TF-IDF em uns 11 pontos de acurácia.
- A busca acerta bem em consultas diretas, como a de déficit fiscal, e encontra notícias sem depender das mesmas palavras.
- O classificador fica muito acima dos baselines, e os erros são em temas que se sobrepõem, não aleatórios.

**O que não funcionou tão bem**
- Atividade Econômica é uma categoria ampla e o modelo erra mais da metade dela.
- As probabilidades do classificador são achatadas e servem mais para comparar previsões entre si do que como confiança de verdade.
- A busca sempre devolve 3 resultados, mesmo quando nada é relevante, e se perde quando a consulta tem dois assuntos.
- A limpeza usa padrões vistos nessas 63 notícias. Com uma fonte nova, precisaria de regras novas.
- Com 48 exemplos rotulados, todas as métricas têm muita variação.

**O que eu faria com mais tempo**
- Usar uma lista de stopwords em português e tratar números e "US$" antes do TF-IDF.
- Ajustar a regularização da regressão logística com validação cruzada aninhada, para não inflar o resultado.
- Testar outros modelos de embedding (por exemplo o `multilingual-e5-small`) usando a precisão@3 para comparar.
- Colocar um score mínimo na busca, para ela poder responder "não achei nada relevante".
- Combinar TF-IDF e embeddings no classificador, e rotular mais notícias, principalmente de Atividade Econômica.
