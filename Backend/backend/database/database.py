import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from backend.database.models import Base

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./recoverai.db")

engine_args = {"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
engine = create_engine(DATABASE_URL, connect_args=engine_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Columns added in v3; an older database without them is rebuilt (it only holds derived results).
_REQUIRED_COLUMNS = {"recoveries": {"policy_rejections", "escalated"}, "attempts": {"provider"}}


def _schema_outdated() -> bool:
    insp = inspect(engine)
    for table, cols in _REQUIRED_COLUMNS.items():
        if insp.has_table(table):
            existing = {c["name"] for c in insp.get_columns(table)}
            if not cols.issubset(existing):
                return True
    return False


def init_db():
    if _schema_outdated():
        Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
