from sqlalchemy  import create_engine
from sqlalchemy.orm import sessionmaker,declarative_base

engine = create_engine(
    "sqlite:///./test.db"
)

session = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)

base = declarative_base()

def get_db_session():
    db = session()

    try :
        yield db

    finally:
        db.close()