# Olist Seller Insights

[![tests](https://github.com/paulfvt/olist-seller-insights/actions/workflows/tests.yml/badge.svg)](https://github.com/paulfvt/olist-seller-insights/actions/workflows/tests.yml)

**Repérer les vendeurs d'une marketplace dont la satisfaction client va chuter, et expliquer pourquoi à partir des avis clients.**

Projet de bout en bout sur les données publiques d'[Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (100 000 commandes, 3 095 vendeurs, Brésil 2016-2018) : pipeline de données, modèle de ML évalué sans fuite de données, explications générées par un LLM et **vérifiées automatiquement**, application web. 100 % gratuit : modèles locaux et offre gratuite d'API, aucune carte bancaire.

**▶ [Démo en ligne](https://olist-seller-insights.streamlit.app/)** : sans installation. Si l'application est en veille, cliquer sur le bouton de réveil et patienter un moment.

![Classement des vendeurs à risque](docs/img/app_classement.jpg)

## En bref

| | |
|---|---|
| **Données** | Pipeline Bronze → Silver → Gold dans DuckDB, 6 contrôles de cohérence automatiques |
| **Traduction** | 40 641 avis traduits du portugais vers l'anglais en local (MarianMT), 77 % au sens intact sur un échantillon relu |
| **Machine learning** | Prédiction à 90 jours, découpage temporel avec purge, comparée à une règle métier, **y compris quand elle gagne** |
| **LLM** | Causes et actions pour chaque vendeur à risque ; chaque chiffre et chaque citation est contrôlé : 10/10 réponses valides |
| **Application** | Streamlit : classement, fiche vendeur, explication avec les avis d'origine, onglet « limites » |
| **Qualité** | 131 tests (pytest), dont un test anti-fuite de données et un test de l'application complète, aussi sur la base de démo |

## Le problème

Sur une marketplace, un vendeur qui accumule les mauvaises notes coûte des clients à toute la plateforme. L'équipe qui accompagne les vendeurs a besoin de deux choses :

1. **savoir qui regarder** : parmi des milliers de vendeurs, lesquels risquent de décrocher dans les prochains mois ?
2. **savoir quoi leur dire** : un score ne suffit pas, il faut la cause (retards, produits non conformes, remboursements…) et une action concrète.

Ce projet y répond avec un score de risque (ML) et une explication en langage naturel (LLM), fondée sur les KPI du vendeur et sur ce que disent ses clients.

## Architecture

```mermaid
flowchart TB
    A[9 CSV Kaggle] --> B[(Bronze : texte brut)]
    B --> C[(Silver : typé, nettoyé)]
    C --> T[Traduction PT → EN<br/>MarianMT local + cache]
    C --> G[(Gold : KPI vendeurs)]
    C --> M[Modèle de risque<br/>features avant T, cible après T]
    M --> R[(Scores de risque)]
    T --> L[LLM Groq gpt-oss-120b]
    G --> L
    R --> L
    L --> V{Validation : schéma,<br/>chiffres, citations}
    V -- erreurs : 1 nouvel essai --> L
    V -- valide --> E[(Explications)]
    R --> APP[Application Streamlit]
    G --> APP
    E --> APP
```

| Étape | Module | Rôle |
|---|---|---|
| Bronze | `bronze.py` | Charge les CSV tels quels, tout en texte, avec leur provenance |
| Silver | `silver.py` | Types vérifiés (une valeur imprévue fait échouer le pipeline au lieu de devenir NULL), drapeaux d'incohérence, attribution avis → vendeur |
| Traduction | `translate.py` | PT → EN en local, par phrase, avec cache et reprise après interruption |
| Gold | `gold.py` | KPI par vendeur et par mois (retards, remises tardives au transporteur, annulations, notes) |
| Features | `features.py` | Instantanés mensuels : features strictement avant la date T, cible sur les 90 jours suivants |
| Modèle | `model.py` | Baselines, sélection sur validation, test unique, backtest, score des vendeurs actuels |
| LLM | `llm_client.py`, `explain.py` | Client compatible OpenAI (cache, quotas, backoff), prompt, validation, nouvel essai |
| Évaluation | `evaluate.py` | Revérification indépendante, grilles de relecture, scores |
| Application | `app.py`, `app_data.py` | Interface Streamlit en lecture seule |

## Résultats

### Modèle de risque

**Cible** : au moins 25 % d'avis à 1-2 étoiles sur les 90 prochains jours (vendeurs avec au moins 5 avis). Découpage dans le temps : entraînement 2017-03 → 2017-09, validation 2017-12 → 2018-01, test 2018-04 → 2018-06, avec des mois sacrifiés entre chaque période pour que la cible d'un instantané ne déborde pas sur la période suivante.

| Jeu de test (11,9 % de positifs) | PR-AUC | Précision du top 10 % | PR-AUC, vendeurs jusque-là sains |
|---|---|---|---|
| Hasard | 0,119 | 0,125 | 0,084 |
| Règle : « déjà beaucoup de mauvaises notes » | **0,261** | **0,329** | 0,093 (×1,1) |
| Régression logistique (retenue sur validation) | 0,236 | 0,236 | **0,136 (×1,6)** |

**Lecture honnête** : sur l'ensemble des vendeurs, la règle simple bat le modèle. Le modèle apporte un gain là où la règle est aveugle, sur les vendeurs **encore bien notés** qui vont décrocher. C'est précisément le cas utile en prévention, mais l'écart reste modeste. Sur un backtest glissant antérieur au test, le modèle devance la règle (PR-AUC 0,286 contre 0,269). Les signaux les plus utiles sont les **remises tardives au transporteur**, la durée de livraison et l'historique de notes.

### Explications LLM

![Explication d'un vendeur](docs/img/app_explication.jpg)

| Top 10 des vendeurs à risque, prompt v4 | Résultat |
|---|---|
| Réponses valides (après au plus un nouvel essai) | 10/10 (1,4 essai en moyenne) |
| Citations retrouvées mot pour mot dans l'avis, revérifiées en base | 100 % |
| KPI cités avec la valeur exacte | 100 % |
| Causes appuyées par les avis cités (relecture) | 96 % (25 causes) |
| Vraies causes plutôt que symptômes (relecture) | 62 % en v3 → **100 % en v4** |

Sur un vendeur, le LLM répond « rien à signaler » : aucun de ses KPI n'est pire que la marketplace. Le modèle l'avait classé à risque ; l'explication sert donc aussi de **garde-fou contre les faux positifs**.

### Traduction

- 40 641 avis traduits (35 567 textes uniques), environ 2 h 30 sur le CPU d'un portable, une seule fois grâce au cache.
- Sur 30 avis relus : sens conservé 77 %, partiellement perdu 20 %, perdu 3 %.
- La relecture a révélé des phrases omises par le modèle (3 714 textes concernés, retraduits phrase par phrase) et des hallucinations sur les textes en majuscules (corrigées en normalisant la casse). Il reste 6 échecs connus sur 35 565, documentés dans `reports/eval/translation_checks.json`.

> Les relectures ont été notées par un LLM (Claude), justifications en français dans les grilles de `reports/eval/`, et n'ont pas encore été relues par un humain. Ce sont de petits échantillons : des ordres de grandeur, pas des mesures précises.

## Choix techniques

| Choix | Pourquoi | Alternative écartée |
|---|---|---|
| **DuckDB** | Analytique en SQL sur un seul fichier, sans serveur, rapide sur 1 M de lignes | PostgreSQL : un serveur à installer pour un projet mono-utilisateur ; pandas seul : pas de SQL, tout en mémoire |
| **Bronze en texte brut** | Aucun type deviné, donc aucune perte (codes postaux à zéro initial, dates mal formées) | Inférence automatique des types : erreurs silencieuses |
| **Avis attribués seulement aux commandes à vendeur unique** | Une note sur une commande à plusieurs vendeurs ne dit pas lequel est en cause | Répartir la note entre vendeurs : pénalise un vendeur pour la faute d'un autre |
| **« Remise tardive au transporteur »** comme KPI | C'est le retard imputable au vendeur, contrairement au retard de livraison qui peut venir du transporteur | Retard de livraison seul : injuste envers le vendeur |
| **Traduction locale (MarianMT)** | Gratuite, sans quota, les données ne sortent pas de la machine ; le LLM évalué ne traduit pas ses propres entrées | API de traduction : quotas, coût ; LLM : moins reproductible |
| **Features strictement avant T + test anti-fuite** | Un modèle évalué avec des informations futures paraît excellent et ne vaut rien | Features calculées sur toute la période (tables Gold) : fuite de données |
| **Découpage temporel avec purge** | La cible couvre 90 jours : sans purge, l'entraînement verrait la période de test | Découpage aléatoire : mélange passé et futur |
| **Baseline « règle métier »** | Un modèle qui ne bat pas une règle simple ne justifie pas sa complexité | Comparer seulement au hasard : flatteur |
| **Régression logistique** | Choisie sur validation face au gradient boosting ; lisible | Gradient boosting : un peu moins bon sur validation (PR-AUC 0,316 contre 0,329) |
| **LLM via Groq, format compatible OpenAI** | Offre gratuite sans carte ; un seul client HTTP pour tous les fournisseurs | Mistral : crédits prépayés exigés (novembre 2026) ; SDK propriétaires : un code par fournisseur |
| **Sortie JSON + validation déterministe** | Un LLM produit du texte plausible, pas vrai : chaque nombre doit être un KPI fourni, chaque citation exister dans l'avis, chaque KPI cité être pire que la marketplace | Faire confiance à la réponse ; faire juger le LLM par un autre LLM |
| **Application sans appel LLM** | Elle lit les explications déjà validées : pas de clé, pas de quota, jamais de réponse invalide affichée | Générer à la volée : lent, limité par le quota, non vérifiable avant affichage |

## Limites

- **Le modèle de risque est un outil de tri, pas une preuve.** Il ne bat la règle simple que sur les vendeurs jusque-là sains, et sur des effectifs modestes (environ 1 500 instantanés de test).
- **Données anciennes et figées** (2016-2018) : le score est calculé « au 1er septembre 2018 ». Aucune validation sur des données récentes n'est possible.
- **Seuls 10 vendeurs ont une explication**, pour rester dans le quota gratuit. Les autres se génèrent à la demande (`--seller`).
- **Les causes du LLM restent des hypothèses** appuyées sur quelques avis. Certaines s'appuient sur des écarts de KPI minimes ou établissent des liens spéculatifs (« les remises tardives expliquent les articles manquants »).
- **Le 100 % de « vraies causes » est en partie garanti par construction** : depuis la v4, un contrôle rejette les titres qui ne parlent que de la note.
- **Relecture faite par un LLM** sur 30 traductions et 25 causes, pas par un humain natif portugais.
- **La traduction automatique reste imparfaite** : 20 % de sens partiellement perdu sur l'échantillon. Les explications citent l'anglais, l'application montre aussi le portugais d'origine.
- **Avis des commandes multi-vendeurs exclus** (1,3 % des avis), faute de pouvoir les attribuer.

## Lancer le projet

Prérequis : Linux ou WSL2, Python 3.11+, environ 3 Go d'espace (dépendances 1,9 Go, modèle de traduction 0,6 Go, données 0,2 Go).

```bash
git clone https://github.com/paulfvt/olist-seller-insights.git
cd olist-seller-insights
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env   # puis renseigner GROQ_API_KEY (gratuit, sans carte : console.groq.com)
```

Télécharger le [dataset Olist sur Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) et placer les 9 CSV dans `data/raw/`. Ensuite :

```bash
python -m olist_insights.bronze          # CSV -> bronze
python -m olist_insights.silver          # bronze -> silver
python -m olist_insights.translate       # avis PT -> EN (≈ 2 h 30 sur CPU, reprend où il s'est arrêté)
python -m olist_insights.gold            # KPI vendeurs + contrôles de cohérence
python -m olist_insights.model           # entraînement, évaluation, scores -> reports/model_metrics.json
python -m olist_insights.explain --top 10   # explications LLM (≈ 5 min avec les limites de l'offre gratuite)
python -m olist_insights.evaluate        # contrôles a posteriori -> reports/eval/
streamlit run app.py                     # http://localhost:8501
```

Chaque étape est idempotente : la relancer donne le même résultat. Les traductions et les réponses du LLM sont en cache, donc une relance ne refait aucun calcul ni aucun appel déjà fait.

**Démo en ligne** : `python -m olist_insights.demo` extrait de la base complète une petite base versionnée (`demo/olist_demo.duckdb`, 2,4 Mo : tables Gold, scores, explications validées et avis cités). Streamlit Community Cloud lance `demo/streamlit_app.py` avec `demo/requirements.txt`, qui ne contient que les dépendances de l'application (ni torch ni transformers).

### Tests

```bash
pytest                    # 131 tests ; ceux qui lisent la vraie base sont ignorés si elle est absente
RUN_SLOW=1 pytest         # + le test qui charge le vrai modèle de traduction
```

Les mêmes tests tournent sur GitHub Actions à chaque push (`.github/workflows/tests.yml`). Un second job n'installe que les dépendances de la démo en ligne, pour vérifier qu'elle ne casse pas.

## Structure

```
src/olist_insights/   code du pipeline (un module par étape, chacun lançable avec python -m)
app.py                application Streamlit
tests/                tests unitaires et d'intégration
reports/              métriques du modèle et évaluations (versionnées)
demo/                 démo en ligne : point d'entrée, dépendances légères, petite base versionnée
docs/img/             captures d'écran
data/                 CSV, base DuckDB, caches (non versionné)
```

## Crédits

- Données : Olist, [Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), licence CC BY-NC-SA 4.0.
- Traduction : [Helsinki-NLP/opus-mt-ROMANCE-en](https://huggingface.co/Helsinki-NLP/opus-mt-ROMANCE-en).
- LLM : `openai/gpt-oss-120b` via [Groq](https://groq.com).
- Code écrit avec l'assistance de Claude (Anthropic).
