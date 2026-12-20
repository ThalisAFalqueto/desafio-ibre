# Classificação de temas

48 notícias com categoria (6 categorias, 8 em cada). Validação cruzada estratificada com 4 partes, repetida 10 vezes (40 rodadas). Média ± desvio padrão.

| Modelo | Acurácia | F1-macro |
|---|---|---|
| Baseline: chuta sempre a mesma categoria | 16.7% ± 0.0% | 4.8% ± 0.0% |
| Baseline: sorteia a categoria | 12.9% ± 9.3% | 12.4% ± 9.2% |
| **TF-IDF + regressão logística (modelo escolhido)** | 80.0% ± 10.5% | 78.1% ± 11.2% |
| TF-IDF + regressão logística, texto bruto (sem a etapa 1) | 68.5% ± 13.0% | 65.8% ± 13.3% |
| Embeddings da etapa 2 + regressão logística (bônus) | 83.5% ± 7.6% | 81.4% ± 9.1% |

## Por categoria (uma rodada de validação cruzada)

```
                        precision    recall  f1-score   support

   Atividade Econômica       0.60      0.38      0.46         8
       Contas Públicas       0.88      0.88      0.88         8
              Inflação       0.73      1.00      0.84         8
   Mercado de Trabalho       0.75      0.75      0.75         8
    Política Monetária       0.80      1.00      0.89         8
Setor Externo e Câmbio       1.00      0.75      0.86         8

              accuracy                           0.79        48
             macro avg       0.79      0.79      0.78        48
          weighted avg       0.79      0.79      0.78        48

```

## Matriz de confusão (linha = categoria real, coluna = prevista)

```
                        Atividade Econômica  Contas Públicas  Inflação  Mercado de Trabalho  Política Monetária  Setor Externo e Câmbio
Atividade Econômica                       3                1         2                    1                   1                       0
Contas Públicas                           0                7         0                    1                   0                       0
Inflação                                  0                0         8                    0                   0                       0
Mercado de Trabalho                       1                0         1                    6                   0                       0
Política Monetária                        0                0         0                    0                   8                       0
Setor Externo e Câmbio                    1                0         0                    0                   1                       6
```

## Erros

| id | título | real | previsto |
|---|---|---|---|
| 6 | Real tem a maior desvalorização entre moedas emergentes em 2024 | Setor Externo e Câmbio | Política Monetária |
| 19 | Confiança da indústria sobe 1,6 ponto em outubro, aponta FGV IBRE | Atividade Econômica | Inflação |
| 23 | Reajustes salariais em negociações coletivas superam a inflação pelo décimo mês seguido | Mercado de Trabalho | Inflação |
| 35 | Câmara aprova regulamentação da reforma tributária e define alíquota de referência | Contas Públicas | Mercado de Trabalho |
| 38 | Importações de bens de capital caem 5% e refletem juros elevados | Setor Externo e Câmbio | Atividade Econômica |
| 43 | IBC-Br indica expansão de 0,3% da atividade econômica em setembro | Atividade Econômica | Política Monetária |
| 44 | Taxa de investimento atinge 17,8% do PIB e acende otimismo sobre a oferta | Atividade Econômica | Mercado de Trabalho |
| 48 | Produção industrial recua 0,9% em abril e interrompe sequência de altas | Atividade Econômica | Inflação |
| 49 | Rendimento médio real dos trabalhadores atinge o maior valor da série | Mercado de Trabalho | Atividade Econômica |
| 59 | Uso da capacidade instalada da indústria sobe para 81,6% em junho | Atividade Econômica | Contas Públicas |

## Palavras com mais peso por categoria (modelo final)

- **Atividade Econômica:** pib, indústria, capacidade, nível, trimestre, produção, cresceu, instalada
- **Contas Públicas:** primário, governo, déficit, despesas, bilhões, arrecadação, tesouro, federal
- **Inflação:** preços, ipca, índice, inflação, consumidor, dos, alimentos, consumidores
- **Mercado de Trabalho:** vagas, trabalho, trabalhadores, formais, caged, mil, salariais, saldo
- **Política Monetária:** selic, copom, expectativas, 10, 50, monetária, política, banco
- **Setor Externo e Câmbio:** us, bilhões, país, exportações, importações, principais, petróleo, acumulado

## Previsões para as notícias sem categoria

A probabilidade é a do modelo final. Com 6 categorias, chutar daria 16,7% para cada.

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

A notícia 47 não tem previsão: foi descartada na etapa 1 porque o texto é só "Dólar.".
