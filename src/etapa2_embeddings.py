# Etapa 2: embeddings
# transforma cada notícia limpa num vetor e salva em dados/embeddings.npy
# a linha i do arquivo é a notícia i de dados/noticias_limpas.json

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
NOTICIAS = RAIZ / "dados" / "noticias_limpas.json"
SAIDA = RAIZ / "dados" / "embeddings.npy"

# multilíngue (entende português), pequeno (roda em CPU, sem API) e treinado para comparar frases pelo significado
MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def texto_da_noticia(noticia):
    # o título resume o assunto da notícia, então ele entra junto com o texto
    return noticia["titulo"] + ". " + noticia["texto_limpo"]


def main():
    with open(NOTICIAS, encoding="utf-8") as f:
        noticias = json.load(f)

    modelo = SentenceTransformer(MODELO)  # na primeira vez, baixa o modelo do Hugging Face
    textos = [texto_da_noticia(n) for n in noticias]

    # o modelo só lê os primeiros max_seq_length tokens (pedaços de palavra); o resto é cortado
    tamanhos = [len(modelo.tokenizer(t)["input_ids"]) for t in textos]
    cortadas = sum(t > modelo.max_seq_length for t in tamanhos)
    print(f"{cortadas} notícia(s) passam do limite de {modelo.max_seq_length} tokens e perdem o final")

    # normalize_embeddings: todo vetor fica com tamanho 1, aí o produto escalar entre dois vetores já é o cosseno
    embeddings = modelo.encode(textos, normalize_embeddings=True, show_progress_bar=True)

    np.save(SAIDA, embeddings)
    print(f"{embeddings.shape[0]} notícias viraram vetores de {embeddings.shape[1]} números, salvos em {SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
