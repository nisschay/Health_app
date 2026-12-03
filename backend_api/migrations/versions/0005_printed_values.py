"""Each finding keeps the result, unit and range as the report printed them, before any unit conversion."""
import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"


def upgrade() -> None:
    op.add_column("report_findings", sa.Column("printed_result", sa.String(256), nullable=True))
    op.add_column("report_findings", sa.Column("printed_unit", sa.String(64), nullable=True))
    op.add_column("report_findings", sa.Column("printed_range", sa.String(256), nullable=True))


def downgrade() -> None:
    op.drop_column("report_findings", "printed_range")
    op.drop_column("report_findings", "printed_unit")
    op.drop_column("report_findings", "printed_result")
