
"""create predictions table

Revision ID: c3653ec06fbc
Revises:
Create Date: 2027-01-02 04:04:47.832143

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c3653ec06fbc'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create predictions table."""

    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("class_id", sa.Integer(), nullable=False),
        sa.Column("class_name", sa.String(length=100), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("model_version", sa.String(length=50), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id")
    )

    op.create_index(
        "ix_predictions_id",
        "predictions",
        ["id"],
        unique=False
    )


def downgrade() -> None:
    """Drop predictions table."""

    op.drop_index("ix_predictions_id", table_name="predictions")
    op.drop_table("predictions")
