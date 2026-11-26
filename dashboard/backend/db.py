from datetime import datetime, timezone
from sqlalchemy import create_engine, String, Float, Integer, JSON, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from .config import DATABASE, ROOT
(ROOT/'runtime').mkdir(exist_ok=True)
engine=create_engine(DATABASE,connect_args={'check_same_thread':False,'timeout':20} if DATABASE.startswith('sqlite') else {})
Session=sessionmaker(engine,expire_on_commit=False)
class Base(DeclarativeBase): pass
class Job(Base):
    __tablename__='jobs'
    id: Mapped[str]=mapped_column(String,primary_key=True)
    kind: Mapped[str]=mapped_column(String)
    state: Mapped[str]=mapped_column(String,index=True)
    created: Mapped[str]=mapped_column(String,default=lambda:datetime.now(timezone.utc).isoformat())
    name: Mapped[str]=mapped_column(String)
    confidence: Mapped[float]=mapped_column(Float)
    progress: Mapped[float]=mapped_column(Float,default=0)
    error: Mapped[str|None]=mapped_column(Text,nullable=True)
    result: Mapped[dict|None]=mapped_column(JSON,nullable=True)
    summary: Mapped[dict|None]=mapped_column(JSON,nullable=True)
    checkpoint: Mapped[str|None]=mapped_column(String,nullable=True)
def update(job_id,**values):
    with Session.begin() as s:
        j=s.get(Job,job_id)
        for k,v in values.items(): setattr(j,k,v)
def serialize(j): return {c.name:getattr(j,c.name) for c in j.__table__.columns}
