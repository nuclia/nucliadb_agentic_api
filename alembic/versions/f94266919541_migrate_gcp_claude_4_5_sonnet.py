"""migrate gcp-claude-4-5-sonnet

Revision ID: f94266919541
Revises: 62c817bd3550
Create Date: 2026-12-03 07:15:06.899485

"""

from typing import Sequence, Union

from alembic import op
from nucliadb_agentic_api.db.llm_migration_utils import migrate_llm_models

# revision identifiers, used by Alembic.
revision: str = "f94266919541"
down_revision: Union[str, Sequence[str], None] = "62c817bd3550"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    migrate_llm_models(
        op.get_bind(),
        {
            "gcp-claude-4-5-sonnet": "gcp-claude-5-5-sonnet",
        },
    )


def downgrade() -> None:
    """Downgrade schema."""
    pass
