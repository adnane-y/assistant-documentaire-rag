"""Rédige une réponse à partir des passages trouvés, avec un LLM local (Ollama).

Usage : python src/repondre.py "Sous quel délai faut-il signaler une fuite de données ?"
"""

import os
import re
import sys

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

MODELE_LLM = os.environ.get("MODELE_LLM", "qwen2.5:3b")
REFUS = "Je ne trouve pas la réponse dans les documents."

CONSIGNE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tu réponds en français à partir des extraits numérotés, et uniquement à partir d'eux.\n"
            "Réponds en une à trois phrases. Après chaque information, cite le numéro de l'extrait, par exemple [2].\n"
            f"Si les extraits ne contiennent pas la réponse, écris seulement : {REFUS}",
        ),
        (
            "human",
            "Extraits :\n{extraits}\n\nQuestion : {question}\n\n"
            "Réponse courte, avec le numéro de l'extrait utilisé entre crochets :",
        ),
    ]
)


def llm() -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(model=MODELE_LLM, temperature=0, seed=0, num_ctx=4096, num_predict=250)


def numeroter(passages: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {p.page_content}" for i, p in enumerate(passages, start=1))


def repondre(question: str, passages: list[Document], modele: BaseChatModel) -> str:
    chaine = CONSIGNE | modele | StrOutputParser()
    return chaine.invoke({"extraits": numeroter(passages), "question": question}).strip()


def sources_citees(reponse: str, passages: list[Document]) -> list[Document]:
    """Les passages réellement cités, par numéro ou par article. Une source inventée est ignorée."""
    # Le LLM écrit [1], [1, 3] ou [1][3].
    groupes = re.findall(r"\[([\d,\s]+)\]", reponse)
    numeros = dict.fromkeys(int(n) for g in groupes for n in re.findall(r"\d+", g))
    citees = [n - 1 for n in numeros if 1 <= n <= len(passages)]
    # Le LLM écrit aussi « selon l'article 8 » : on garde ce numéro s'il fait partie des passages fournis.
    for article in re.findall(r"\barticle (\d+)", reponse, flags=re.IGNORECASE):
        citees += [i for i, p in enumerate(passages) if p.metadata.get("section") == f"Article {article}"][:1]
    return [passages[i] for i in dict.fromkeys(citees)]


def a_refuse(reponse: str) -> bool:
    return "ne trouve pas la réponse" in reponse


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    from chercher import moteur_reglements

    trouves = moteur_reglements().chercher(sys.argv[1])
    texte = repondre(sys.argv[1], trouves, llm())
    print(f"\n{texte}\n")
    for source in sources_citees(texte, trouves):
        print("- {document}, {section}, page {page}".format(**source.metadata))
