from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, inspect, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

SQLALCHEMY_DATABASE_URL = "sqlite:///./imarpe_svm.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class UserDB(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String)

class DatasetDB(Base):
    """Dataset subido por el usuario. Persiste en disco + BD para no depender
    del cache en memoria (corrige la perdida de datasets al reiniciar)."""
    __tablename__ = "datasets"
    id = Column(String, primary_key=True, index=True)   # file_id (uuid)
    user_id = Column(Integer)
    filename = Column(String)
    stored_path = Column(String)
    target_column = Column(String, nullable=True)
    preprocess_config = Column(Text, nullable=True)     # JSON
    classes = Column(Text, nullable=True)               # JSON
    rows = Column(Integer)
    columns = Column(Integer)
    created_at = Column(DateTime, default=datetime.now)

class ExecutionDB(Base):
    __tablename__ = "executions"
    id = Column(String, primary_key=True, index=True)
    user_id = Column(Integer)
    date = Column(DateTime, default=datetime.now)
    model = Column(String)
    algorithm = Column(String)          # SVM1..SVM5 | SKLEARN
    variant = Column(String, nullable=True)  # ww | cs (SVM3)
    kernel = Column(String)
    c = Column(Float)
    gamma = Column(String)
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    balanced_acc = Column(Float)
    roc_auc = Column(Float)
    iterations = Column(Integer)
    train_time = Column(Float)
    status = Column(String)
    confusion_matrix = Column(Text)     # JSON
    roc_data = Column(Text)             # JSON: curvas ROC por clase
    classes = Column(Text)              # JSON: nombres de clases
    features_used = Column(Text)        # JSON
    dataset_name = Column(String)

Base.metadata.create_all(bind=engine)

def _migrate_executions():
    """Migracion ligera para SQLite: agrega columnas nuevas a una BD existente
    sin necesidad de borrar imarpe_svm.db."""
    insp = inspect(engine)
    if "executions" not in insp.get_table_names():
        return
    existing = {c["name"] for c in insp.get_columns("executions")}
    new_columns = {
        "algorithm": "VARCHAR",
        "variant": "VARCHAR",
        "balanced_acc": "FLOAT",
        "train_time": "FLOAT",
        "roc_data": "TEXT",
        "classes": "TEXT",
    }
    with engine.connect() as conn:
        for name, col_type in new_columns.items():
            if name not in existing:
                conn.execute(text(f"ALTER TABLE executions ADD COLUMN {name} {col_type}"))
        conn.commit()

_migrate_executions()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
