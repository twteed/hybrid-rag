"""Tests for the SQLAlchemy database module."""

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from hybrid_rag.config import Settings
from hybrid_rag.database import (
    Base,
    Department,
    Employee,
    Product,
    Sale,
    _seed,
    get_schema_description,
    init_db,
)


@pytest.fixture
def session_factory(tmp_path):
    settings = Settings(db_url=f"sqlite:///{tmp_path}/test.db")
    return init_db(settings)


@pytest.fixture
def session(session_factory):
    s = session_factory()
    yield s
    s.close()


def test_tables_created(session):
    engine = session.get_bind()
    from sqlalchemy import inspect as sa_inspect
    inspector = sa_inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"departments", "employees", "products", "sales"} <= tables


def test_departments_seeded(session):
    depts = session.query(Department).all()
    assert len(depts) == 4
    names = {d.name for d in depts}
    assert "Engineering" in names


def test_employees_seeded(session):
    emps = session.query(Employee).all()
    assert len(emps) == 12
    alice = session.query(Employee).filter_by(name="Alice Chen").one()
    assert alice.title == "VP of Engineering"
    assert alice.salary == 195_000


def test_employee_department_relationship(session):
    alice = session.query(Employee).filter_by(name="Alice Chen").one()
    assert alice.department_rel.name == "Engineering"


def test_products_seeded(session):
    products = session.query(Product).all()
    assert len(products) == 7


def test_sales_seeded(session):
    sales = session.query(Sale).all()
    assert len(sales) == 15


def test_sales_relationships(session):
    sale = session.query(Sale).first()
    assert sale.product_rel is not None
    assert sale.employee_rel is not None


def test_raw_select_works(session):
    result = session.execute(text("SELECT COUNT(*) as cnt FROM employees"))
    assert result.fetchone()[0] == 12


def test_aggregate_via_orm(session):
    from sqlalchemy import func
    avg_salary = session.query(func.avg(Employee.salary)).scalar()
    assert avg_salary is not None
    assert avg_salary > 0


def test_schema_description(session):
    engine = session.get_bind()
    schema = get_schema_description(engine)
    assert "employees" in schema
    assert "departments" in schema
    assert "REFERENCES" in schema


def test_seed_idempotent(session_factory):
    with session_factory() as session:
        _seed(session)
        assert session.query(Department).count() == 4
