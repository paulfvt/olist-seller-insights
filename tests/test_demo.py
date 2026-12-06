import json
from pathlib import Path

import duckdb
import pytest

from olist_insights import app_data
from olist_insights.demo import DEMO_DB, build_demo

MODEL = app_data.DEFAULT_LLM_MODEL


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "full.duckdb"
    with duckdb.connect(str(path)) as c:
        c.execute("CREATE SCHEMA gold; CREATE SCHEMA silver")
        for t in ["seller_kpis", "seller_monthly", "seller_risk"]:
            c.execute(f"CREATE TABLE gold.{t} AS SELECT * FROM (VALUES ('s1'), ('s2')) v(seller_id)")
        c.execute("""CREATE TABLE gold.seller_explanations (seller_id VARCHAR, model VARCHAR,
            prompt_version VARCHAR, valid BOOLEAN, review_ids JSON)""")
        c.executemany("INSERT INTO gold.seller_explanations VALUES (?, ?, ?, ?, ?)", [
            ("s1", MODEL, "v4", True, json.dumps({"R1": "rA", "R2": "rB"})),
            ("s2", MODEL, "v4", False, json.dumps({"R1": "rC"})),   # invalide : jamais copiée
            ("s2", MODEL, "v3", True, json.dumps({"R1": "rC"})),    # ancienne version : non copiée
        ])
        c.execute("""CREATE TABLE silver.seller_reviews AS SELECT * FROM (VALUES
            ('rA', 's1'), ('rB', 's2'), ('rC', 's2'), ('rD', 's1')) v(review_id, seller_id)""")
        c.execute("""CREATE TABLE silver.review_translations AS SELECT * FROM (VALUES
            ('rA', 'a'), ('rB', 'b'), ('rC', 'c'), ('rD', 'd')) v(review_id, review_en)""")
    return path


def test_build_demo_keeps_only_what_the_app_shows(source, tmp_path):
    target = tmp_path / "demo" / "demo.duckdb"
    counts = build_demo(source, target, prompt_version="v4", model=MODEL)
    assert counts["gold.seller_kpis"] == 2 and "main.kept" not in counts
    with duckdb.connect(str(target), read_only=True) as c:
        assert c.execute("SELECT seller_id, prompt_version FROM gold.seller_explanations").fetchall() == [("s1", "v4")]
        # rB est cité pour s1 mais appartient à s2 : pas copié ; rD n'est montré à aucun LLM
        assert c.execute("SELECT review_id FROM silver.seller_reviews").fetchall() == [("rA",)]
    # reconstruction : le fichier est remplacé, pas complété
    assert build_demo(source, target, prompt_version="v4", model=MODEL) == counts


# --- La démo versionnée doit tourner avec l'application actuelle ---

@pytest.mark.skipif(not DEMO_DB.is_file(), reason="base de démo absente")
def test_demo_app_runs(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("OLIST_DUCKDB_PATH", str(DEMO_DB))
    monkeypatch.setenv("OLIST_DEMO", "1")
    entry = Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py"
    at = AppTest.from_file(str(entry), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("Démo en ligne" in i.value for i in at.info)
    assert any("Cause 1" in e.label for e in at.expander)
