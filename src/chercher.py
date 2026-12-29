"""Trois façons de retrouver les bons passages : par le sens, par les mots, ou les deux.

Usage : python src/chercher.py    construit l'index Chroma
"""

import hashlib
import re
import unicodedata

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from corpus import DONNEES, charger_reglements

MODELE_VECTEURS = "intfloat/multilingual-e5-small"  # multilingue et assez léger pour un processeur
MOTS_VIDES = set(
    "a au aux avec ce ces cette d dans de des du elle en est et il ils l la le les leur lui mais n ne on ou par pas"
    " pour qu que quel quelle quelles quels qui s sa se ses si son sont sur un une y dois doit peut puis je mon ma mes"
    " t c j m comment quand combien".split()
)


def vecteurs() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings  # import lent, inutile aux tests

    # Ce modèle a été entraîné avec ces deux préfixes : sans eux, il cherche moins bien.
    return HuggingFaceEmbeddings(
        model_name=MODELE_VECTEURS,
        encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
        query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
    )


def mots(texte: str) -> list[str]:
    sans_accents = unicodedata.normalize("NFKD", texte.lower()).encode("ascii", "ignore").decode()
    # On coupe les mots à 6 lettres pour rapprocher « notifier » et « notification ».
    return [m[:6] for m in re.findall(r"[a-z0-9]+", sans_accents.replace("'", " ")) if m not in MOTS_VIDES]


def fusionner(classements: list[list[int]], k: int = 60) -> list[int]:
    """Fusion par rangs (RRF) : un passage bien classé dans les deux listes passe devant."""
    points: dict[int, float] = {}
    for classement in classements:
        for rang, identifiant in enumerate(classement, start=1):
            points[identifiant] = points.get(identifiant, 0) + 1 / (k + rang)
    return sorted(points, key=points.get, reverse=True)


class Moteur:
    def __init__(self, passages: list[Document], modele: Embeddings, dossier: str | None = None):
        self.passages = passages
        self.bm25 = BM25Okapi([mots(p.page_content) for p in passages])
        # Le nom dépend du contenu : deux documents différents n'écrasent jamais leurs index.
        empreinte = hashlib.sha256("".join(p.page_content for p in passages).encode()).hexdigest()[:16]
        self.chroma = Chroma(
            f"passages-{empreinte}",
            modele,
            persist_directory=dossier,
            collection_metadata={"hnsw:space": "cosine"},
        )
        if self.chroma._collection.count() != len(passages):  # index absent ou interrompu
            self.chroma.reset_collection()
            for i in range(0, len(passages), 500):
                lot = passages[i : i + 500]
                self.chroma.add_documents(lot, ids=[str(i + j) for j in range(len(lot))])

    def par_le_sens(self, question: str, n: int) -> list[int]:
        return [int(d.id) for d in self.chroma.similarity_search(question, k=n)]

    def par_les_mots(self, question: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(mots(question))
        return sorted(range(len(scores)), key=lambda i: -scores[i])[:n]

    def hybride(self, question: str, n: int) -> list[int]:
        return fusionner([self.par_le_sens(question, 30), self.par_les_mots(question, 30)])[:n]

    def chercher(self, question: str, n: int = 5) -> list[Document]:
        """Méthode retenue après comparaison des trois (voir evaluer.py)."""
        return [self.passages[i] for i in self.par_le_sens(question, n)]


def moteur_reglements() -> Moteur:
    return Moteur(charger_reglements(), vecteurs(), str(DONNEES / "chroma"))


if __name__ == "__main__":
    print(f"Index prêt : {len(moteur_reglements().passages)} passages")
