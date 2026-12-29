"""Mesure la recherche, puis les réponses du LLM, sur des questions dont on connaît la réponse.

Usage : python src/evaluer.py              recherche et réponses
        python src/evaluer.py --recherche  recherche seule, sans Ollama
"""

import json
import sys
import time
from pathlib import Path
from statistics import mean, median

from chercher import Moteur, moteur_reglements
from repondre import MODELE_LLM, a_refuse, llm, repondre, sources_citees

DOSSIER = Path(__file__).resolve().parent.parent / "evaluation"


def rang_du_bon_article(moteur: Moteur, identifiants: list[int], attendus: list[str]) -> int | None:
    for rang, i in enumerate(identifiants, start=1):
        m = moteur.passages[i].metadata
        if f"{m['document']}, {m['section']}" in attendus:
            return rang
    return None


def evaluer_recherche(moteur: Moteur, questions: list[dict]) -> dict:
    resultats = {}
    for nom, methode in (("sens", moteur.par_le_sens), ("mots", moteur.par_les_mots), ("hybride", moteur.hybride)):
        rangs = [rang_du_bon_article(moteur, methode(q["question"], 10), q["sources"]) for q in questions]
        resultats[nom] = {
            "bon_article_en_1er": round(mean(r == 1 for r in rangs), 3),
            "bon_article_dans_les_5": round(mean(r is not None and r <= 5 for r in rangs), 3),
            "mrr_10": round(mean(1 / r if r else 0 for r in rangs), 3),
        }
        print(nom, resultats[nom])
        print("  hors du top 5 :", [q["question"] for q, r in zip(questions, rangs, strict=True) if not r or r > 5])
    return resultats


def normaliser(texte: str) -> str:
    return " ".join(texte.lower().replace(".", " ").split())


def evaluer_reponses(moteur: Moteur, questions: list[dict], hors_sujet: list[str]) -> tuple[dict, list[dict]]:
    modele, details = llm(), []
    for q in [q for q in questions if "attendu" in q] + [{"question": h} for h in hors_sujet]:
        debut = time.monotonic()
        passages = moteur.chercher(q["question"])
        reponse = repondre(q["question"], passages, modele)
        citees = [f"{p.metadata['document']}, {p.metadata['section']}" for p in sources_citees(reponse, passages)]
        detail = {"question": q["question"], "reponse": reponse, "sources": citees}
        if "attendu" in q:
            detail["exacte"] = any(normaliser(a) in normaliser(reponse) for a in q["attendu"])
            detail["bonne_source"] = any(c in q["sources"] for c in citees)
        else:
            detail["refus"] = a_refuse(reponse)
        detail["duree_s"] = round(time.monotonic() - debut, 1)
        details.append(detail)
        print(json.dumps(detail, ensure_ascii=False), flush=True)

    connues = [d for d in details if "exacte" in d]
    pieges = [d for d in details if "refus" in d]
    bilan = {
        "modele": MODELE_LLM,
        "questions": len(connues),
        "reponses_exactes": sum(d["exacte"] for d in connues),
        "bonne_source_citee": sum(d["bonne_source"] for d in connues),
        "questions_hors_sujet": len(pieges),
        "refus_corrects": sum(d["refus"] for d in pieges),
        "duree_mediane_s": median(d["duree_s"] for d in details),
    }
    return bilan, details


def main() -> None:
    jeu = json.loads((DOSSIER / "questions.json").read_text())
    moteur = moteur_reglements()
    resultats = {
        "passages": len(moteur.passages),
        "questions": len(jeu["questions"]),
        "recherche": evaluer_recherche(moteur, jeu["questions"]),
    }
    if "--recherche" not in sys.argv:
        resultats["reponses"], details = evaluer_reponses(moteur, jeu["questions"], jeu["hors_sujet"])
        (DOSSIER / "reponses.json").write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n")
    texte = json.dumps(resultats, indent=2, ensure_ascii=False)
    (DOSSIER / "resultats.json").write_text(texte + "\n")
    print(texte)


if __name__ == "__main__":
    main()
