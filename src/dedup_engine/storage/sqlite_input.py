"""Read the original raw_products payloads without modifying the database."""
import json
import sqlite3
from pathlib import Path


def load_products(db_path):
    path = Path(db_path).resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as conn:
        products = [json.loads(row[0]) for row in conn.execute("SELECT payload FROM raw_products")]
    assert products, "Empty dataset"
    return products
