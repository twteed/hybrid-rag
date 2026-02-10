"""SQL database module — SQLAlchemy ORM models with LangChain integration.

Defines the relational schema using SQLAlchemy declarative models and provides
helpers for text-to-SQL operations.
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import (
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    Date,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from hybrid_rag.config import Settings, get_settings


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


class Department(Base):
    __tablename__ = "departments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    budget: Mapped[float] = mapped_column(Float, nullable=False)
    head: Mapped[str] = mapped_column(String, nullable=False)

    employees: Mapped[list["Employee"]] = relationship(back_populates="department_rel")


class Employee(Base):
    __tablename__ = "employees"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    department_id: Mapped[int] = mapped_column(ForeignKey("departments.id"), nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False)
    salary: Mapped[float] = mapped_column(Float, nullable=False)
    hire_date: Mapped[date] = mapped_column(Date, nullable=False)

    department_rel: Mapped["Department"] = relationship(back_populates="employees")
    sales: Mapped[list["Sale"]] = relationship(back_populates="employee_rel")


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    category: Mapped[str] = mapped_column(String, nullable=False)
    price: Mapped[float] = mapped_column(Float, nullable=False)
    stock: Mapped[int] = mapped_column(Integer, nullable=False)

    sales: Mapped[list["Sale"]] = relationship(back_populates="product_rel")


class Sale(Base):
    __tablename__ = "sales"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), nullable=False)
    employee_id: Mapped[int] = mapped_column(ForeignKey("employees.id"), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    total: Mapped[float] = mapped_column(Float, nullable=False)
    sale_date: Mapped[date] = mapped_column(Date, nullable=False)

    product_rel: Mapped["Product"] = relationship(back_populates="sales")
    employee_rel: Mapped["Employee"] = relationship(back_populates="sales")


# ---------------------------------------------------------------------------
# Seed data
# ---------------------------------------------------------------------------

def _seed(session: Session) -> None:
    """Populate with sample company data if tables are empty."""
    if session.query(Department).count() > 0:
        return

    departments = [
        Department(id=1, name="Engineering", budget=2_000_000, head="Alice Chen"),
        Department(id=2, name="Sales", budget=1_500_000, head="Bob Martinez"),
        Department(id=3, name="Marketing", budget=800_000, head="Carol Williams"),
        Department(id=4, name="HR", budget=600_000, head="David Kim"),
    ]
    session.add_all(departments)
    session.flush()

    employees = [
        Employee(id=1,  name="Alice Chen",       department_id=1, title="VP of Engineering",    salary=195_000, hire_date=date(2019, 3, 15)),
        Employee(id=2,  name="Bob Martinez",      department_id=2, title="VP of Sales",          salary=185_000, hire_date=date(2019, 6, 1)),
        Employee(id=3,  name="Carol Williams",    department_id=3, title="VP of Marketing",      salary=175_000, hire_date=date(2020, 1, 10)),
        Employee(id=4,  name="David Kim",         department_id=4, title="HR Director",          salary=155_000, hire_date=date(2020, 4, 20)),
        Employee(id=5,  name="Eva Johansson",     department_id=1, title="Senior Engineer",      salary=165_000, hire_date=date(2020, 8, 1)),
        Employee(id=6,  name="Frank Okafor",      department_id=1, title="Engineer",             salary=130_000, hire_date=date(2021, 2, 14)),
        Employee(id=7,  name="Grace Liu",         department_id=2, title="Sales Manager",        salary=140_000, hire_date=date(2021, 5, 3)),
        Employee(id=8,  name="Hiro Tanaka",       department_id=1, title="Engineer",             salary=128_000, hire_date=date(2021, 9, 12)),
        Employee(id=9,  name="Irene Novak",       department_id=3, title="Marketing Specialist", salary=95_000,  hire_date=date(2022, 1, 18)),
        Employee(id=10, name="James Brown",       department_id=2, title="Sales Representative", salary=85_000,  hire_date=date(2022, 6, 25)),
        Employee(id=11, name="Karen Patel",       department_id=4, title="HR Specialist",        salary=88_000,  hire_date=date(2022, 9, 1)),
        Employee(id=12, name="Liam O'Brien",      department_id=1, title="Junior Engineer",      salary=105_000, hire_date=date(2023, 1, 15)),
    ]
    session.add_all(employees)
    session.flush()

    products = [
        Product(id=1, name="CloudSync Pro",       category="Software", price=299.99,  stock=999),
        Product(id=2, name="DataVault Enterprise", category="Software", price=799.99,  stock=999),
        Product(id=3, name="SecureNet Firewall",   category="Hardware", price=1299.99, stock=150),
        Product(id=4, name="QuickDash Analytics",  category="Software", price=149.99,  stock=999),
        Product(id=5, name="SmartHub Router",      category="Hardware", price=499.99,  stock=300),
        Product(id=6, name="DevOps Toolkit",       category="Software", price=199.99,  stock=999),
        Product(id=7, name="BackupMax NAS",        category="Hardware", price=899.99,  stock=80),
    ]
    session.add_all(products)
    session.flush()

    sales = [
        Sale(id=1,  product_id=1, employee_id=2,  quantity=10, total=2999.90,  sale_date=date(2024, 1, 15)),
        Sale(id=2,  product_id=2, employee_id=7,  quantity=5,  total=3999.95,  sale_date=date(2024, 1, 22)),
        Sale(id=3,  product_id=3, employee_id=10, quantity=3,  total=3899.97,  sale_date=date(2024, 2, 5)),
        Sale(id=4,  product_id=4, employee_id=2,  quantity=20, total=2999.80,  sale_date=date(2024, 2, 18)),
        Sale(id=5,  product_id=1, employee_id=7,  quantity=15, total=4499.85,  sale_date=date(2024, 3, 1)),
        Sale(id=6,  product_id=5, employee_id=10, quantity=8,  total=3999.92,  sale_date=date(2024, 3, 12)),
        Sale(id=7,  product_id=6, employee_id=2,  quantity=25, total=4999.75,  sale_date=date(2024, 3, 28)),
        Sale(id=8,  product_id=2, employee_id=7,  quantity=10, total=7999.90,  sale_date=date(2024, 4, 10)),
        Sale(id=9,  product_id=7, employee_id=10, quantity=4,  total=3599.96,  sale_date=date(2024, 4, 22)),
        Sale(id=10, product_id=3, employee_id=2,  quantity=6,  total=7799.94,  sale_date=date(2024, 5, 5)),
        Sale(id=11, product_id=1, employee_id=7,  quantity=12, total=3599.88,  sale_date=date(2024, 5, 15)),
        Sale(id=12, product_id=4, employee_id=10, quantity=30, total=4499.70,  sale_date=date(2024, 6, 1)),
        Sale(id=13, product_id=5, employee_id=2,  quantity=5,  total=2499.95,  sale_date=date(2024, 6, 18)),
        Sale(id=14, product_id=6, employee_id=7,  quantity=18, total=3599.82,  sale_date=date(2024, 7, 2)),
        Sale(id=15, product_id=2, employee_id=10, quantity=8,  total=6399.92,  sale_date=date(2024, 7, 20)),
    ]
    session.add_all(sales)
    session.commit()


# ---------------------------------------------------------------------------
# Database initialization
# ---------------------------------------------------------------------------

def init_db(settings: Settings | None = None) -> sessionmaker:
    """Create engine, tables, seed data, and return a sessionmaker."""
    settings = settings or get_settings()
    engine = create_engine(settings.db_url, echo=False)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as session:
        _seed(session)
    return factory


def get_schema_description(engine) -> str:
    """Return a human-readable schema description for LLM context."""
    from sqlalchemy import inspect as sa_inspect

    inspector = sa_inspect(engine)
    parts: list[str] = []
    for table_name in sorted(inspector.get_table_names()):
        columns = inspector.get_columns(table_name)
        fks = inspector.get_foreign_keys(table_name)
        fk_map = {fk["constrained_columns"][0]: fk for fk in fks}

        col_lines: list[str] = []
        for col in columns:
            line = f"  {col['name']} {col['type']}"
            if col.get("primary_key"):
                line += " PRIMARY KEY"
            if col["name"] in fk_map:
                ref = fk_map[col["name"]]
                line += f" REFERENCES {ref['referred_table']}({ref['referred_columns'][0]})"
            col_lines.append(line)
        parts.append(f"TABLE {table_name} (\n" + ",\n".join(col_lines) + "\n)")
    return "\n\n".join(parts)
