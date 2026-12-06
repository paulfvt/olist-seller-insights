"""Base de démonstration : extrait de la base complète, versionné, pour la démo en ligne.

Pourquoi ?
----------
La base complète (≈ 100 Mo) se reconstruit à partir des CSV Kaggle et de 2 h 30 de
traduction : impossible sur un hébergement gratuit. L'application n'a besoin que des
tables Gold, des scores, des explications validées et des avis cités : quelques Mo.

Ce qui est copié :
- gold.seller_kpis, gold.seller_monthly, gold.seller_risk : en entier (les moyennes de la
  marketplace se calculent sur tous les vendeurs) ;
- gold.seller_explanations : seulement les explications VALIDES de la version de prompt
  et du modèle affichés par l'application ;
- silver.seller_reviews et silver.review_translations : seulement les avis montrés au LLM
  pour ces explications (ceux que l'application peut afficher).

Les données restent celles du dataset public Olist (identifiants déjà anonymisés),
licence CC BY-NC-SA 4.0.

Lancement : python -m olist_insights.demo
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import duckdb

from olist_insights.app_data import DEFAULT_LLM_MODEL
from olist_insights.config import PROJECT_ROOT, load_settings
from olist_insights.explain import PROMPT_VERSION
from olist_insights.logging_utils import setup_logging

logger = logging.getLogger(__name__)

DEMO_DB = PROJECT_ROOT / "demo" / "olist_demo.duckdb"
FULL_TABLES = ["gold.seller_kpis", "gold.seller_monthly", "gold.seller_risk"]


def build_demo(source: Path, target: Path, prompt_version: str = PROMPT_VERSION,
               model: str = DEFAULT_LLM_MODEL) -> dict[str, int]:
    """Construit la base de démo à partir de la base complète. Retourne le nombre de lignes par table."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)  # reconstruction complète : pas de restes d'une version précédente
    with duckdb.connect(str(target)) as con:
        con.execute("ATTACH ? AS src (READ_ONLY)", [str(source)])
        con.execute("CREATE SCHEMA gold; CREATE SCHEMA silver")
        for table in FULL_TABLES:
            con.execute(f"CREATE TABLE {table} AS SELECT * FROM src.{table}")
        con.execute(
            """
            CREATE TABLE gold.seller_explanations AS
            SELECT * FROM src.gold.seller_explanations
            WHERE valid AND prompt_version = ? AND model = ?
            """,
            [prompt_version, model],
        )
        # avis montrés au LLM (review_ids : {"R1": review_id, ...}), restreints au bon vendeur
        con.execute(
            """
            CREATE TEMP TABLE kept AS
            SELECT DISTINCT e.seller_id, j.value ->> '$' AS review_id
            FROM gold.seller_explanations e, json_each(e.review_ids) j
            """
        )
        con.execute(
            """
            CREATE TABLE silver.seller_reviews AS
            SELECT s.* FROM src.silver.seller_reviews s
            JOIN kept k ON k.review_id = s.review_id AND k.seller_id = s.seller_id
            """
        )
        con.execute(
            """
            CREATE TABLE silver.review_translations AS
            SELECT t.* FROM src.silver.review_translations t
            WHERE t.review_id IN (SELECT review_id FROM kept)
            """
        )
        con.execute("DETACH src")
        counts = {f"{s}.{t}": n for s, t, n in con.execute(
            "SELECT schema_name, table_name, estimated_size FROM duckdb_tables() WHERE NOT temporary ORDER BY 1, 2").fetchall()}
        con.execute("CHECKPOINT")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Construit la base de démo (versionnée) pour la démo en ligne.")
    parser.add_argument("--output", type=Path, default=DEMO_DB)
    args = parser.parse_args(argv)
    settings = load_settings()
    setup_logging(settings.log_level)
    counts = build_demo(settings.duckdb_path, args.output)
    for table, n in counts.items():
        logger.info("%-34s %6d lignes", table, n)
    logger.info("Base de démo : %s (%.1f Mo)", args.output, args.output.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
