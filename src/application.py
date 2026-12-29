"""Interface de questions-réponses.

Usage : streamlit run src/application.py
"""

import streamlit as st

from chercher import Moteur, moteur_reglements, vecteurs
from corpus import decouper, lire_pages
from repondre import a_refuse, llm, repondre, sources_citees

st.set_page_config(page_title="Assistant documentaire", layout="centered")
st.title("Assistant documentaire")


@st.cache_resource(show_spinner="Indexation du RGPD et du règlement IA…")
def moteur_par_defaut() -> Moteur:
    return moteur_reglements()


@st.cache_resource(show_spinner="Indexation de votre PDF…", max_entries=3)
def moteur_personnel(nom: str, _fichier, identifiant: str) -> Moteur | None:
    passages = decouper(lire_pages(_fichier), nom)
    return Moteur(passages, vecteurs()) if passages else None


fichier = st.sidebar.file_uploader("Interroger votre propre PDF", type="pdf")
if fichier:
    moteur = moteur_personnel(fichier.name, fichier, fichier.file_id)
    st.caption(f"Document : {fichier.name}")
else:
    moteur = moteur_par_defaut()
    st.caption("Documents : RGPD (2016/679) et règlement européen sur l'IA (2024/1689)")

if moteur is None:
    st.error("Ce PDF ne contient pas de texte. Il s'agit sans doute d'un document scanné.")
    st.stop()

question = st.text_input("Votre question", placeholder="Sous quel délai faut-il signaler une fuite de données ?")
if question:
    passages = moteur.chercher(question)
    try:
        with st.spinner("Rédaction de la réponse…"):
            reponse = repondre(question, passages, llm())
    except ConnectionError:
        st.error("Ollama ne répond pas. Lancez-le avec `ollama serve`.")
        st.stop()
    st.markdown(reponse)
    citees = sources_citees(reponse, passages)
    if not citees and not a_refuse(reponse):
        st.warning("Cette réponse ne cite aucune source. Vérifiez-la dans les passages ci-dessous.")
    st.subheader("Sources citées" if citees else "Passages consultés")
    for p in citees or passages:
        with st.expander("{document}, {section}, page {page}".format(**p.metadata)):
            st.write(p.page_content)
