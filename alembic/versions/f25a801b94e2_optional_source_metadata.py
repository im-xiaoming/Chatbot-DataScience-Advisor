"""Allow missing provenance fields on documents and chunks."""
from alembic import op

revision = "f25a801b94e2"
down_revision = "63034c35fb4f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for table in ("docs", "chunks"):
        for column in ("license", "normalized_at", "pipeline_version"):
            op.alter_column(table, column, nullable=True)


def downgrade() -> None:
    for table in ("docs", "chunks"):
        for column in ("license", "normalized_at", "pipeline_version"):
            op.alter_column(table, column, nullable=False)
