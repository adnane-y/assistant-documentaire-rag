# Assistant documentaire sur le RGPD et le règlement européen sur l'IA

Posez une question en français : l'assistant cherche dans les PDF officiels, rédige une réponse et cite l'article et la page. Tout tourne en local, sans clé d'API. On peut aussi lui donner son propre PDF.

![Interface](application.png)

```mermaid
flowchart LR
    PDF[PDF officiels] --> D[Découpage<br/>par article] --> V[Vecteurs E5] --> C[(ChromaDB)]
    Q[Question] --> C --> P[5 passages] --> L[LLM local<br/>Ollama] --> R[Réponse<br/>+ sources]
```

## Résultats

**Recherche**, sur 44 questions dont le bon article est connu. Les questions sont écrites avec des mots courants, pas ceux de la loi.

| Méthode | Bon article en 1er | Bon article dans les 5 premiers |
|---|---:|---:|
| Par les mots (BM25) | 48 % | 59 % |
| Hybride (fusion des deux) | 66 % | 77 % |
| **Par le sens (retenue)** | **73 %** | **86 %** |

La recherche hybride est souvent conseillée. Ici, elle fait moins bien : « fuite de données » n'apparaît pas dans la loi, qui parle de « violation ».

**Réponses** de `qwen2.5:3b`, sur 14 questions à réponse précise et 6 questions hors sujet :

| Mesure | Valeur |
|---|---:|
| Bon article cité | 12 sur 14 |
| Mot ou chiffre attendu présent | 8 sur 14 |
| Refus de répondre hors sujet | 6 sur 6 |

Toutes les réponses sont dans [`evaluation/reponses.json`](evaluation/reponses.json), erreurs comprises. Elles viennent du workflow [Chaîne complète](.github/workflows/chaine-complete.yml) sur GitHub Actions.

## Lancer le projet

Il faut Python 3.11 ou plus et [Ollama](https://ollama.com).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b

python src/chercher.py                    # télécharge les PDF et construit l'index
streamlit run src/application.py
python src/evaluer.py                     # refait les mesures
pytest
```

La variable `MODELE_LLM` permet d'essayer un autre modèle d'Ollama.

## Choix techniques

- **Découpage par article.** Un passage ne mélange jamais deux articles, donc la source citée est exacte. Le programme s'arrête s'il ne retrouve pas les 99 articles du RGPD et les 113 du règlement IA.
- **Titre répété dans chaque passage.** Sans lui, la fin d'un long article ne dit plus de quoi elle parle.
- **Considérants écartés.** Ils expliquent la loi, mais n'obligent à rien.
- **Sources vérifiées.** Un numéro inventé par le LLM n'est jamais affiché comme source.

Avant les deux derniers changements de découpage (titres et considérants), le bon article arrivait en premier dans 57 % des cas, contre 73 % aujourd'hui.

## Limites

- **L'assistant se trompe encore.** Il répond « 10 jours » au lieu de 15 pour signaler un incident grave : le bon article est cité, mais le LLM a pris le délai d'un cas particulier. Il faut toujours lire la source.
- Le PDF perd les exposants : le seuil de 10²⁵ opérations est lu « 1025 ».
- Le score de 8 sur 14 cherche un mot précis dans la réponse. Il est approximatif dans les deux sens.
- Les 44 questions ont aussi servi à choisir les réglages. Le résultat sur des questions nouvelles serait sans doute un peu plus bas.
- Sur le serveur de test sans carte graphique, une réponse prend environ 80 secondes.
- Les textes sont ceux publiés à l'origine au Journal officiel, sans leurs modifications ultérieures. Ce n'est pas un conseil juridique.

Projet réalisé avec l'aide d'un assistant IA (Claude Code).
