"""Replace retired OpenAI GPT-5 models and o3 in agent and source configs."""

from alembic import op
from nucliadb_agentic_api.db.llm_migration_utils import migrate_llm_models

revision = "c42a79df80e1"
down_revision = "f94266919541"
branch_labels = None
depends_on = None


def upgrade() -> None:
    migrate_llm_models(
        op.get_bind(),
        {
            "chatgpt-5": "chatgpt-5.6-terra",
            "chatgpt-5-mini": "chatgpt-5.6-luna",
            "chatgpt-5-nano": "chatgpt-5.6-luna",
            "chatgpt-o3": "chatgpt-5.6-sol",
        },
    )


def downgrade() -> None:
    pass
