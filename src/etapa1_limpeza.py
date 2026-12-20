# Etapa 1: limpeza dos textos
# lê dados/noticias_brutas.json e salva dados/noticias_limpas.json, com o texto limpo em "texto_limpo"

import html
import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "dados" / "noticias_brutas.json"
SAIDA = RAIZ / "dados" / "noticias_limpas.json"

# notícias com menos palavras que isso não têm conteúdo para buscar nem classificar (caso da 47)
MIN_PALAVRAS = 5

# parágrafos inteiros que não fazem parte da notícia (achados na exploração)
PADROES_LIXO = [
    # links e rodapé de site
    r"Leia também:.*",
    r"Fonte:.*",
    r"Compartilhe:.*",
    r"Todos os direitos reservados.*",
    r"Receba as notícias no seu e-mail.*",
    r"Publicidade",
    # linhas de data e autoria, nos formatos que apareceram trocando os números por #
    r"Por Redação \| \d+ de \w+ de \d+",       # Por Redação | 1 de novembro de 2024
    r"Publicado em: \d+/\d+/\d+ às \d+h\d+",   # Publicado em: 15/10/2024 às 12h20
    r"Atualizado em \d+-\d+-\d+ \d+:\d+:\d+",  # Atualizado em 2024-09-27 16:50:00
    r"\d+/\d+/\d+ - \d+h\d+ \| Economia",      # 15/10/2024 - 12h20 | Economia
    r"\d+/\d+/\d+ – Nota à Imprensa",          # 30/10/2024 – Nota à Imprensa
    r"\[\d+/\d+/\d+ \d+:\d+\]",                # [15/10/2024 12:20]
    r"\d+/\d+/\d+",                            # 15/10/2024 sozinha
]


def eh_lixo(paragrafo):
    # fullmatch: só descarta se o parágrafo inteiro for lixo, nunca um pedaço de notícia
    return any(re.fullmatch(padrao, paragrafo) for padrao in PADROES_LIXO)


def limpar_texto(texto):
    # 1. tira <script> e comentários junto com o conteúdo (se tirar só as tags, o código fica no texto)
    texto = re.sub(r"<script.*?</script>", " ", texto, flags=re.DOTALL | re.IGNORECASE)
    texto = re.sub(r"<!--.*?-->", " ", texto, flags=re.DOTALL)

    # 2. quebra em parágrafos nos <p>, <div>, <br/> e \n
    pedacos = re.split(r"</?(?:p|div)[^>]*>|<br\s*/?>|\n", texto)

    paragrafos = []
    for p in pedacos:
        p = re.sub(r"<[^>]+>", "", p)        # tira as tags que sobraram (<a>, <strong>, <span>...)
        p = html.unescape(p)                 # &ccedil; -> ç, &nbsp; -> espaço
        p = re.sub(r"\s+", " ", p).strip()   # vários espaços viram um só
        if p and not eh_lixo(p):
            paragrafos.append(p)

    return " ".join(paragrafos)


def main():
    with open(ENTRADA, encoding="utf-8") as f:
        noticias = json.load(f)

    for n in noticias:
        n["texto_limpo"] = limpar_texto(n["texto"])

    # originais antes das cópias "Replicado de", para a cópia ser a descartada
    noticias.sort(key=lambda n: (n["fonte"].startswith("Replicado de"), n["id"]))

    limpas = []
    textos_vistos = {}
    for n in noticias:
        if len(n["texto_limpo"].split()) < MIN_PALAVRAS:
            print(f"descartada id {n['id']}: só tem {n['texto_limpo']!r}")
        elif n["texto_limpo"] in textos_vistos:
            print(f"descartada id {n['id']}: mesmo texto da id {textos_vistos[n['texto_limpo']]}")
        else:
            textos_vistos[n["texto_limpo"]] = n["id"]
            limpas.append({
                "id": n["id"],
                "titulo": n["titulo"].strip(),
                "texto_limpo": n["texto_limpo"],
                "categoria": n["categoria"],
                "data": n["data"],
                "fonte": n["fonte"],
            })

    limpas.sort(key=lambda n: n["id"])

    # conferência: nada do lixo achado na exploração pode ter sobrado
    for n in limpas:
        for sobra in ["<", ">", "&nbsp", "&#", "Leia também", "dataLayer", "Publicidade"]:
            assert sobra not in n["texto_limpo"], f"sobrou {sobra!r} na id {n['id']}"

    with open(SAIDA, "w", encoding="utf-8") as f:
        json.dump(limpas, f, ensure_ascii=False, indent=2)

    print(f"{len(noticias)} notícias lidas, {len(limpas)} salvas em {SAIDA.relative_to(RAIZ)}")
    print(f"{sum(n['categoria'] is None for n in limpas)} sem categoria")


if __name__ == "__main__":
    main()
