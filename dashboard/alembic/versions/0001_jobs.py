"""Persistent inspection jobs."""
from alembic import op
import sqlalchemy as sa
revision='0001'
down_revision=None
branch_labels=None
depends_on=None
def upgrade():
    op.create_table('jobs',sa.Column('id',sa.String(),primary_key=True),sa.Column('kind',sa.String(),nullable=False),sa.Column('state',sa.String(),nullable=False),sa.Column('created',sa.String(),nullable=False),sa.Column('name',sa.String(),nullable=False),sa.Column('confidence',sa.Float(),nullable=False),sa.Column('progress',sa.Float(),nullable=False),sa.Column('error',sa.Text(),nullable=True),sa.Column('result',sa.JSON(),nullable=True),sa.Column('checkpoint',sa.String(),nullable=True))
    op.create_index('ix_jobs_state','jobs',['state'])
def downgrade():
    op.drop_index('ix_jobs_state',table_name='jobs'); op.drop_table('jobs')
