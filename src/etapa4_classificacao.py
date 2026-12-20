# Etapa 4: classificação de temas
# treina um classificador (TF-IDF + regressão logística) nas notícias com categoria,
# avalia com validação cruzada e prevê a categoria das notícias que vieram sem
#
# saídas: resultados/previsoes.csv (id, categoria_prevista) e resultados/classificacao.md (métricas, erros e previsões)

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline

RAIZ = Path(__file__).resolve().parent.parent
NOTICIAS = RAIZ / "dados" / "noticias_limpas.json"
BRUTAS = RAIZ / "dados" / "noticias_brutas.json"
EMBEDDINGS = RAIZ / "dados" / "embeddings.npy"
PREVISOES = RAIZ / "resultados" / "previsoes.csv"
RELATORIO = RAIZ / "resultados" / "classificacao.md"

SEED = 42


def texto_da_noticia(noticia):
    # o mesmo texto usado nos embeddings da etapa 2: título + texto limpo
    return noticia["titulo"] + ". " + noticia["texto_limpo"]


def novo_modelo():
    # o TF-IDF fica DENTRO do pipeline: em cada rodada da validação, o vocabulário é aprendido só com as notícias de treino
    return make_pipeline(
        TfidfVectorizer(sublinear_tf=True, max_df=0.5),  # max_df: ignora palavras que estão em mais da metade das notícias ("de", "o", "que"...)
        LogisticRegression(max_iter=1000),
    )


def main():
    with open(NOTICIAS, encoding="utf-8") as f:
        noticias = json.load(f)
    with open(BRUTAS, encoding="utf-8") as f:
        brutas = {n["id"]: n["texto"] for n in json.load(f)}
    embeddings = np.load(EMBEDDINGS)

    com_categoria = [i for i, n in enumerate(noticias) if n["categoria"]]
    sem_categoria = [i for i, n in enumerate(noticias) if not n["categoria"]]

    textos = [texto_da_noticia(noticias[i]) for i in com_categoria]
    y = np.array([noticias[i]["categoria"] for i in com_categoria])
    print(f"{len(com_categoria)} notícias com categoria para treinar, {len(sem_categoria)} para prever")

    # --- 1. validação: compara o modelo com baselines e com outras formas de representar o texto ---
    # poucos dados (8 por categoria): um único split treino/teste seria muito instável,
    # então a validação cruzada estratificada (4 partes, mesma proporção de categorias em cada) é repetida 10 vezes
    validacao = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEED)

    textos_brutos = [noticias[i]["titulo"] + ". " + brutas[noticias[i]["id"]] for i in com_categoria]
    candidatos = {
        "Baseline: chuta sempre a mesma categoria": (DummyClassifier(strategy="most_frequent"), textos),
        "Baseline: sorteia a categoria": (DummyClassifier(strategy="stratified", random_state=SEED), textos),
        "**TF-IDF + regressão logística (modelo escolhido)**": (novo_modelo(), textos),
        "TF-IDF + regressão logística, texto bruto (sem a etapa 1)": (novo_modelo(), textos_brutos),
        "Embeddings da etapa 2 + regressão logística (bônus)": (LogisticRegression(max_iter=1000), embeddings[com_categoria]),
    }

    linhas = ["# Classificação de temas", "",
              f"{len(com_categoria)} notícias com categoria (6 categorias, 8 em cada). "
              "Validação cruzada estratificada com 4 partes, repetida 10 vezes (40 rodadas). Média ± desvio padrão.", "",
              "| Modelo | Acurácia | F1-macro |", "|---|---|---|"]
    print("\nmodelo | acurácia | f1-macro")
    for nome, (modelo, X) in candidatos.items():
        r = cross_validate(modelo, X, y, cv=validacao, scoring=["accuracy", "f1_macro"])
        acc, f1 = r["test_accuracy"], r["test_f1_macro"]
        print(f"{nome} | {acc.mean():.3f} ± {acc.std():.3f} | {f1.mean():.3f} ± {f1.std():.3f}")
        linhas.append(f"| {nome} | {acc.mean():.1%} ± {acc.std():.1%} | {f1.mean():.1%} ± {f1.std():.1%} |")

    # --- 2. onde o modelo erra: cada notícia é prevista por um modelo que não a viu no treino ---
    previstas = cross_val_predict(novo_modelo(), textos, y, cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED))
    categorias = sorted(set(y))
    matriz = pd.DataFrame(confusion_matrix(y, previstas, labels=categorias), index=categorias, columns=categorias)

    linhas += ["", "## Por categoria (uma rodada de validação cruzada)", "", "```",
               classification_report(y, previstas, zero_division=0), "```",
               "", "## Matriz de confusão (linha = categoria real, coluna = prevista)", "", "```", matriz.to_string(), "```",
               "", "## Erros", "", "| id | título | real | previsto |", "|---|---|---|---|"]
    for i, real, prevista in zip(com_categoria, y, previstas):
        if real != prevista:
            linhas.append(f"| {noticias[i]['id']} | {noticias[i]['titulo']} | {real} | {prevista} |")
    print(f"\nerros na rodada de validação: {(y != previstas).sum()} de {len(y)}")

    # --- 3. modelo final: treina com todas as notícias com categoria ---
    modelo = novo_modelo().fit(textos, y)

    # palavras com mais peso em cada categoria: mostra se o modelo aprendeu coisas que fazem sentido
    vocabulario = modelo[0].get_feature_names_out()
    coeficientes = modelo[1].coef_
    linhas += ["", "## Palavras com mais peso por categoria (modelo final)", ""]
    for c, categoria in enumerate(modelo[1].classes_):
        top = vocabulario[np.argsort(coeficientes[c])[::-1][:8]]
        linhas.append(f"- **{categoria}:** {', '.join(top)}")

    # --- 4. previsões para as notícias sem categoria ---
    textos_novos = [texto_da_noticia(noticias[i]) for i in sem_categoria]
    probabilidades = modelo.predict_proba(textos_novos)
    ordem = np.argsort(probabilidades, axis=1)[:, ::-1]  # categorias da mais para a menos provável, para cada notícia

    previsoes = pd.DataFrame({
        "id": [noticias[i]["id"] for i in sem_categoria],
        "categoria_prevista": modelo.classes_[ordem[:, 0]],
    })
    PREVISOES.parent.mkdir(exist_ok=True)
    previsoes.to_csv(PREVISOES, index=False, encoding="utf-8")

    linhas += ["", "## Previsões para as notícias sem categoria", "",
               "A probabilidade é a do modelo final. Com 6 categorias, chutar daria 16,7% para cada.", "",
               "| id | título | prevista | prob. | 2ª opção | prob. |", "|---|---|---|---|---|---|"]
    for linha, i in enumerate(sem_categoria):
        p1, p2 = ordem[linha, 0], ordem[linha, 1]
        linhas.append(f"| {noticias[i]['id']} | {noticias[i]['titulo']} | {modelo.classes_[p1]} | {probabilidades[linha, p1]:.0%} "
                      f"| {modelo.classes_[p2]} | {probabilidades[linha, p2]:.0%} |")
    linhas += ["", "A notícia 47 não tem previsão: foi descartada na etapa 1 porque o texto é só \"Dólar.\".", ""]

    RELATORIO.write_text("\n".join(linhas), encoding="utf-8")
    print(f"\nprevisões salvas em {PREVISOES.relative_to(RAIZ)}, relatório em {RELATORIO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
