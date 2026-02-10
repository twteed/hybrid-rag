"""SQL database module — manages structured data in SQLite."""

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).parent.parent / "data" / "company.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    department TEXT NOT NULL,
    title TEXT NOT NULL,
    salary REAL NOT NULL,
    hire_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS departments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    budget REAL NOT NULL,
    head TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL,
    stock INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sales (
    id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products(id),
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    quantity INTEGER NOT NULL,
    total REAL NOT NULL,
    sale_date TEXT NOT NULL
);
"""

SEED_SQL = """
INSERT OR IGNORE INTO departments (id, name, budget, head) VALUES
    (1, 'Engineering', 2000000, 'Alice Chen'),
    (2, 'Sales', 1500000, 'Bob Martinez'),
    (3, 'Marketing', 800000, 'Carol Williams'),
    (4, 'HR', 600000, 'David Kim');

INSERT OR IGNORE INTO employees (id, name, department, title, salary, hire_date) VALUES
    (1, 'Alice Chen', 'Engineering', 'VP of Engineering', 195000, '2019-03-15'),
    (2, 'Bob Martinez', 'Sales', 'VP of Sales', 185000, '2019-06-01'),
    (3, 'Carol Williams', 'Marketing', 'VP of Marketing', 175000, '2020-01-10'),
    (4, 'David Kim', 'HR', 'HR Director', 155000, '2020-04-20'),
    (5, 'Eva Johansson', 'Engineering', 'Senior Engineer', 165000, '2020-08-01'),
    (6, 'Frank Okafor', 'Engineering', 'Engineer', 130000, '2021-02-14'),
    (7, 'Grace Liu', 'Sales', 'Sales Manager', 140000, '2021-05-03'),
    (8, 'Hiro Tanaka', 'Engineering', 'Engineer', 128000, '2021-09-12'),
    (9, 'Irene Novak', 'Marketing', 'Marketing Specialist', 95000, '2022-01-18'),
    (10, 'James Brown', 'Sales', 'Sales Representative', 85000, '2022-06-25'),
    (11, 'Karen Patel', 'HR', 'HR Specialist', 88000, '2022-09-01'),
    (12, 'Liam O''Brien', 'Engineering', 'Junior Engineer', 105000, '2023-01-15');

INSERT OR IGNORE INTO products (id, name, category, price, stock) VALUES
    (1, 'CloudSync Pro', 'Software', 299.99, 999),
    (2, 'DataVault Enterprise', 'Software', 799.99, 999),
    (3, 'SecureNet Firewall', 'Hardware', 1299.99, 150),
    (4, 'QuickDash Analytics', 'Software', 149.99, 999),
    (5, 'SmartHub Router', 'Hardware', 499.99, 300),
    (6, 'DevOps Toolkit', 'Software', 199.99, 999),
    (7, 'BackupMax NAS', 'Hardware', 899.99, 80);

INSERT OR IGNORE INTO sales (id, product_id, employee_id, quantity, total, sale_date) VALUES
    (1, 1, 2, 10, 2999.90, '2024-01-15'),
    (2, 2, 7, 5, 3999.95, '2024-01-22'),
    (3, 3, 10, 3, 3899.97, '2024-02-05'),
    (4, 4, 2, 20, 2999.80, '2024-02-18'),
    (5, 1, 7, 15, 4499.85, '2024-03-01'),
    (6, 5, 10, 8, 3999.92, '2024-03-12'),
    (7, 6, 2, 25, 4999.75, '2024-03-28'),
    (8, 2, 7, 10, 7999.90, '2024-04-10'),
    (9, 7, 10, 4, 3599.96, '2024-04-22'),
    (10, 3, 2, 6, 7799.94, '2024-05-05'),
    (11, 1, 7, 12, 3599.88, '2024-05-15'),
    (12, 4, 10, 30, 4499.70, '2024-06-01'),
    (13, 5, 2, 5, 2499.95, '2024-06-18'),
    (14, 6, 7, 18, 3599.82, '2024-07-02'),
    (15, 2, 10, 8, 6399.92, '2024-07-20');
"""


class Database:
    """Thin wrapper around a SQLite database with schema introspection."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(SCHEMA_SQL)
        cur.executescript(SEED_SQL)
        self._conn.commit()

    def get_schema(self) -> str:
        """Return a human-readable description of all tables and columns."""
        cur = self._conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        tables = [row[0] for row in cur.fetchall()]

        parts: list[str] = []
        for table in tables:
            cur.execute(f"PRAGMA table_info({table})")  # noqa: S608
            cols = cur.fetchall()
            col_lines = [f"  {c['name']} {c['type']}" for c in cols]
            parts.append(f"TABLE {table} (\n" + ",\n".join(col_lines) + "\n)")
        return "\n\n".join(parts)

    def execute(self, sql: str) -> list[dict]:
        """Execute a read-only SQL query and return rows as dicts."""
        sql_stripped = sql.strip().rstrip(";").strip()
        first_word = sql_stripped.split()[0].upper() if sql_stripped else ""
        if first_word not in ("SELECT", "WITH"):
            raise ValueError(f"Only SELECT/WITH queries are allowed, got: {first_word}")
        cur = self._conn.cursor()
        cur.execute(sql)
        columns = [desc[0] for desc in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
