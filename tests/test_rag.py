import json
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))

from chercher import Moteur, fusionner, mots
from corpus import REGLEMENTS, decouper, lire_pages, nettoyer
from evaluer import rang_du_bon_article
from repondre import CONSIGNE, a_refuse, numeroter, repondre, sources_citees

PAGES = [
    "considérant ce qui suit : la protection des données est un droit fondamental de chacun.\n",
    "Article premier\nObjet\nLe présent règlement protège les personnes, comme prévu à l'\nArticle 45\ndu traité.\n"
    "Article 2\nNotification\nLa violation est notifiée à l'autorité dans les 72 heures.\n",
    "Suite de la notification : le retard doit être justifié auprès de l'autorité.\n"
    "ANNEXE I\nListe des autorités compétentes dans chaque État membre.\n",
]


@pytest.fixture(scope="module")
def moteur():
    return Moteur(decouper(PAGES, "Loi"), DeterministicFakeEmbedding(size=16))


def test_un_passage_par_article_avec_sa_page():
    passages = decouper(PAGES, "Loi")
    assert [(p.metadata["section"], p.metadata["page"]) for p in passages] == [
        ("Considérants", 1),
        ("Article 1", 2),
        ("Article 2", 2),
        ("Annexe I", 3),
    ]
    assert "le retard doit être justifié" in passages[2].page_content
    assert passages[2].page_content.startswith("Loi, Article 2 (Notification) : ")


def test_un_pdf_sans_article_est_decoupe_par_page():
    passages = decouper(
        ["Une première page assez longue pour être gardée", "Une deuxième page, elle aussi gardée dans l'index."],
        "Doc",
    )
    assert [(p.metadata["section"], p.metadata["page"]) for p in passages] == [("Page 1", 1), ("Page 2", 2)]


def test_nettoyage():
    assert nettoyer("la protec-\ntion  des\ndonnées") == "la protection des données"


def test_les_accents_et_les_terminaisons_ne_comptent_pas():
    assert mots("Notifier l'autorité") == mots("notification autorite")


def test_fusion_favorise_les_passages_trouves_deux_fois():
    assert fusionner([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_recherche_par_les_mots(moteur):
    trouves = moteur.par_les_mots("délai de notification d'une violation", 3)
    assert rang_du_bon_article(moteur, trouves, ["Loi, Article 2"]) == 1
    assert rang_du_bon_article(moteur, trouves, ["Loi, Article 9"]) is None


def test_reindexer_ne_duplique_pas(tmp_path):
    passages, faux = decouper(PAGES, "Loi"), DeterministicFakeEmbedding(size=16)
    for _ in range(2):
        moteur = Moteur(passages, faux, str(tmp_path))
    assert moteur.chroma._collection.count() == len(passages)
    assert len(moteur.chercher("violation", 3)) == 3


def test_reponse_et_sources():
    passages = [Document("a", metadata={"n": 1}), Document("b", metadata={"n": 2}), Document("c", metadata={"n": 3})]
    reponse = repondre("?", passages, FakeListChatModel(responses=["Dans les 72 heures [2, 3]. Oui [2][9]."]))
    assert [p.metadata["n"] for p in sources_citees(reponse, passages)] == [2, 3]
    article = Document("d", metadata={"section": "Article 8"})
    assert sources_citees("Selon l'article 8, et non l'article 9.", [*passages, article]) == [article]
    assert "[2] b" in CONSIGNE.format(extraits=numeroter(passages), question="?")
    assert not a_refuse(reponse)


def test_les_questions_d_evaluation_pointent_vers_de_vrais_articles():
    jeu = json.loads((RACINE / "evaluation" / "questions.json").read_text())
    for q in jeu["questions"]:
        for source in q["sources"]:
            document, article = source.split(", Article ")
            assert 1 <= int(article) <= REGLEMENTS[document][1]


def test_lecture_d_un_pdf_vide(tmp_path):
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(100, 100)
    w.write(tmp_path / "vide.pdf")
    assert decouper(lire_pages(tmp_path / "vide.pdf"), "Vide") == []
