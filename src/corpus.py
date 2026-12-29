"""Télécharge les PDF officiels et les découpe en passages qui gardent leur source.

Usage : python src/corpus.py    télécharge les deux règlements et affiche un bilan
"""

import re
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

DONNEES = Path(__file__).resolve().parent.parent / "data"
# Office des publications de l'Union européenne : identifiant CELEX et nombre d'articles attendu.
REGLEMENTS = {
    "RGPD": ("32016R0679", 99),
    "Règlement IA": ("32024R1689", 113),
}

DECOUPEUR = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
# Un titre d'article est seul sur sa ligne. « visé à l'article 6 » dans une phrase n'en est pas un.
TITRE_ARTICLE = re.compile(r"^\s*Article\s+(premier|\d+)\s*$", re.MULTILINE)
TITRE_ANNEXE = re.compile(r"^\s*ANNEXE\s+([IVXLC]+)\s*$", re.MULTILINE)
# Haut et bas de page du Journal officiel, à retirer pour ne pas polluer les passages.
EN_TETE = re.compile(
    r"^\s*(\d{1,2}\.\d{1,2}\.\d{4}.*|FR|L\s*\d+/\d+.*|.*Journal officiel de l.Union europ.enne.*"
    r"|JO L.*|ELI: .*|\d+/\d+)\s*$",
    re.MULTILINE,
)


def telecharger(nom: str) -> Path:
    celex, _ = REGLEMENTS[nom]
    chemin = DONNEES / f"{celex}.pdf"
    if chemin.exists():
        return chemin
    DONNEES.mkdir(exist_ok=True)
    # Le serveur exige le type exact du PDF, qui change selon l'année de publication.
    for type_pdf in ("application/pdf", "application/pdf;type=pdfa1a"):
        requete = urllib.request.Request(
            f"http://publications.europa.eu/resource/celex/{celex}",
            headers={"Accept": type_pdf, "Accept-Language": "fra"},
        )
        try:
            with urllib.request.urlopen(requete) as reponse:
                contenu = reponse.read()
        except urllib.error.HTTPError:
            continue
        if contenu.startswith(b"%PDF"):
            chemin.write_bytes(contenu)
            return chemin
    raise ValueError(f"{nom} : PDF introuvable sur publications.europa.eu")


def lire_pages(pdf) -> list[str]:
    """`pdf` est un chemin ou un fichier envoyé dans l'interface."""
    return [EN_TETE.sub("", page.extract_text() or "") for page in PdfReader(pdf).pages]


def nettoyer(texte: str) -> str:
    texte = re.sub(r"(\w)-\n(\w)", r"\1\2", texte)  # mot coupé en fin de ligne
    return re.sub(r"\s+", " ", texte).strip()


def decouper(pages: list[str], nom: str) -> list[Document]:
    """Un passage ne mélange jamais deux articles : la source citée est donc toujours exacte."""
    texte, debuts = "", []
    for page in pages:
        debuts.append(len(texte))
        texte += page + "\n"

    def numero_page(position: int) -> int:
        return sum(debut <= position for debut in debuts)

    titres = titres_dans_l_ordre(TITRE_ARTICLE.finditer(texte))
    if titres:
        annexes = [(m.start(), f"Annexe {m[1]}") for m in TITRE_ANNEXE.finditer(texte, titres[-1][1].end())]
        articles = [(m.start(), f"Article {n}") for n, m in titres]
        bornes = [(0, "Considérants"), *articles, *annexes, (len(texte), "")]
    else:  # PDF quelconque : une section par page
        bornes = [(d, f"Page {i}") for i, d in enumerate(debuts, start=1)] + [(len(texte), "")]

    passages = []
    for (debut, section), (fin, _) in zip(bornes, bornes[1:], strict=False):
        # Le titre de l'article est répété dans chacun de ses passages : sans lui, la fin d'un long
        # article ne dit plus de quoi elle parle.
        titre = f" ({t})" if titres and section != "Considérants" and (t := titre_de(texte[debut:fin])) else ""
        position = debut
        for morceau in DECOUPEUR.split_text(texte[debut:fin]):
            # Deux passages voisins se recouvrent : on cherche le suivant à partir du début du précédent.
            position = max(texte.find(morceau, position), position)
            if len(contenu := nettoyer(morceau)) < 40:
                continue
            passages.append(
                Document(
                    page_content=f"{nom}, {section}{titre} : {contenu}",
                    metadata={"document": nom, "section": section, "page": numero_page(position)},
                )
            )
    return passages


def titre_de(section: str) -> str:
    """La ligne qui suit « Article 17 », par exemple « Droit à l'effacement »."""
    lignes = [ligne for ligne in map(nettoyer, section.strip().splitlines()) if ligne]
    return lignes[1] if len(lignes) > 1 and len(lignes[1]) <= 150 else ""


def titres_dans_l_ordre(trouves: Iterable[re.Match]) -> list[tuple[int, re.Match]]:
    """Garde la suite 1, 2, 3… et écarte les titres d'articles d'autres lois cités dans le texte."""
    titres, attendu = [], 1
    for m in trouves:
        numero = 1 if m[1] == "premier" else int(m[1])
        if numero == attendu:
            titres.append((numero, m))
            attendu += 1
    return titres


def charger_reglements() -> list[Document]:
    passages = []
    for nom, (_, attendu) in REGLEMENTS.items():
        nouveaux = decouper(lire_pages(telecharger(nom)), nom)
        articles = {s for p in nouveaux if (s := p.metadata["section"]).startswith("Article")}
        if len(articles) != attendu:
            raise ValueError(f"{nom} : {attendu} articles attendus, {len(articles)} trouvés")
        print(f"{nom} : {len(articles)} articles, {len(nouveaux)} passages")
        # Les considérants expliquent le texte mais n'obligent à rien : on ne répond qu'avec les règles.
        passages += [p for p in nouveaux if p.metadata["section"] != "Considérants"]
    return passages


if __name__ == "__main__":
    charger_reglements()
