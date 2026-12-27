"""Add server-side response timing without mixing it with old inference timings."""

import sqlalchemy as sa
from alembic import op

revision: str = "72f08d5bc137"
down_revision: str = "3e54381d2102"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("predictions", sa.Column("response_ms", sa.Double(), nullable=True))


def downgrade() -> None:
    op.drop_column("predictions", "response_ms")
