from alembic import context
from backend.db import engine, Base
config=context.config
if context.is_offline_mode():
    from backend.config import DATABASE
    context.configure(url=DATABASE,target_metadata=Base.metadata,literal_binds=True)
    with context.begin_transaction(): context.run_migrations()
else:
    with engine.connect() as connection:
        context.configure(connection=connection,target_metadata=Base.metadata,render_as_batch=True)
        with context.begin_transaction(): context.run_migrations()
