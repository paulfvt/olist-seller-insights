"""Point d'entrée de la démo en ligne (Streamlit Community Cloud).

Community Cloud lance `streamlit run demo/streamlit_app.py` depuis la racine du dépôt et
installe demo/requirements.txt (prioritaire sur celui de la racine) : seulement les
bibliothèques de l'application, sans torch ni transformers.
Ce fichier rend le paquet importable, pointe vers la base de démo, puis exécute app.py.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # plutôt que « pip install -e . », non documenté sur Community Cloud
os.environ.setdefault("OLIST_DUCKDB_PATH", str(ROOT / "demo" / "olist_demo.duckdb"))
os.environ["OLIST_DEMO"] = "1"

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
