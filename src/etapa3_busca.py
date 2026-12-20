# Etapa 3: busca semântica
# recebe uma consulta em texto livre e devolve as 3 notícias mais parecidas, com o score (similaridade de cosseno)
#
# uso:
#   python src/etapa3_busca.py "minha consulta"   -> busca a consulta
#   python src/etapa3_busca.py                    -> roda as queries do desafio e salva em resultados/busca.md

import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from etapa2_embeddings import MODELO  # a consulta tem que virar vetor com o MESMO modelo das notícias

RAIZ = Path(__file__).resolve().parent.parent
NOTICIAS = RAIZ / "dados" / "noticias_limpas.json"
BRUTAS = RAIZ / "dados" / "noticias_brutas.json"
EMBEDDINGS = RAIZ / "dados" / "embeddings.npy"
SAIDA = RAIZ / "resultados" / "busca.md"

QUERIES = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "comida mais cara no supermercado",  # query própria: não usa nenhuma palavra das notícias de inflação de alimentos
]


def buscar(consulta, modelo, noticias, embeddings, k=3):
    q = modelo.encode(consulta, normalize_embeddings=True)
    scores = embeddings @ q                    # produto escalar com cada notícia = cosseno, porque tudo está normalizado
    melhores = np.argsort(scores)[::-1][:k]    # argsort ordena do menor pro maior; [::-1] inverte; [:k] pega os k primeiros
    return [(noticias[i], float(scores[i])) for i in melhores]


def precisao_por_categoria(noticias, embeddings, k=3):
    # não existe gabarito de relevância, então a categoria serve de referência:
    # cada notícia com categoria vira consulta, e conta quantos dos k vizinhos mais próximos têm a mesma categoria
    similaridades = embeddings @ embeddings.T
    com_categoria = [i for i, n in enumerate(noticias) if n["categoria"]]
    acertos = []
    for i in com_categoria:
        vizinhos = [j for j in np.argsort(similaridades[i])[::-1] if j != i and j in com_categoria][:k]
        acertos.append(np.mean([noticias[j]["categoria"] == noticias[i]["categoria"] for j in vizinhos]))
    return float(np.mean(acertos))


def main():
    with open(NOTICIAS, encoding="utf-8") as f:
        noticias = json.load(f)
    embeddings = np.load(EMBEDDINGS)
    assert len(noticias) == len(embeddings), "rode a etapa 2 de novo: embeddings e notícias não batem"

    modelo = SentenceTransformer(MODELO)

    # com argumento: busca só a consulta passada
    if len(sys.argv) > 1:
        consulta = " ".join(sys.argv[1:])
        for noticia, score in buscar(consulta, modelo, noticias, embeddings):
            print(f"{score:.3f} | id {noticia['id']} | {noticia['titulo']}")
        return

    # sem argumento: roda as queries do desafio e salva o resultado
    linhas = ["# Resultados da busca semântica", ""]
    for consulta in QUERIES:
        print(f"\n{consulta}")
        linhas += [f"## {consulta}", "", "| # | score | id | categoria | título |", "|---|---|---|---|---|"]
        for posicao, (noticia, score) in enumerate(buscar(consulta, modelo, noticias, embeddings), start=1):
            categoria = noticia["categoria"] or "(sem categoria)"
            print(f"  {score:.3f} | id {noticia['id']} | {categoria} | {noticia['titulo']}")
            linhas.append(f"| {posicao} | {score:.3f} | {noticia['id']} | {categoria} | {noticia['titulo']} |")
        linhas.append("")

    # 6 categorias com 8 notícias cada: no acaso, um vizinho tem a mesma categoria 7 em 47 vezes (~15%)
    precisao = precisao_por_categoria(noticias, embeddings)
    print(f"\nprecisão@3 pela categoria: {precisao:.1%} (no acaso, ~15%)")

    # mesma avaliação com o texto bruto (sem a etapa 1), para ver quanto a limpeza muda a busca
    with open(BRUTAS, encoding="utf-8") as f:
        brutas = {n["id"]: n["texto"] for n in json.load(f)}
    embeddings_brutos = modelo.encode([n["titulo"] + ". " + brutas[n["id"]] for n in noticias], normalize_embeddings=True)
    precisao_bruta = precisao_por_categoria(noticias, embeddings_brutos)
    print(f"precisão@3 com o texto bruto: {precisao_bruta:.1%}")

    linhas += ["## Avaliação pela categoria", "",
               f"Usando cada notícia com categoria como consulta, {precisao:.1%} dos 3 vizinhos mais próximos "
               "têm a mesma categoria que ela (no acaso, ~15%).", "",
               f"Com o texto bruto, sem a limpeza da etapa 1, o mesmo número é {precisao_bruta:.1%}.", ""]

    SAIDA.parent.mkdir(exist_ok=True)
    SAIDA.write_text("\n".join(linhas), encoding="utf-8")
    print(f"\nsalvo em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
