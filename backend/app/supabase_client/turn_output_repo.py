import logging
from typing import Any, Dict, List, Optional

try:
    from backend.app.supabase_client.client import get_supabase_client
except ImportError:
    from app.supabase_client.client import get_supabase_client

logger = logging.getLogger("backend.app.supabase_client.turn_output_repo")

_STAGE2_COLUMNS = (
    "coaching_suggestion",
    "escalation_risk",
    "reply_evaluation",
    "agent_statuses",
    "token_usage",
    "shared_memory",
)


def _is_missing_column_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "pgrst204" in msg
        or "42703" in msg
        or ("column" in msg and ("does not exist" in msg or "could not find" in msg))
    )


class TurnOutputRepository:
    """Persists all per-turn agent outputs atomically for one customer message."""

    def __init__(self, client: Optional[Any] = None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = get_supabase_client()
        return self._client

    def _upsert_or_insert(self, record: Dict[str, Any]) -> Dict[str, Any]:
        message_id = record.get("message_id")
        try:
            response = self.client.table("agent_turn_outputs").upsert(
                record,
                on_conflict="message_id",
            ).execute()
            return response.data[0] if response.data else record
        except Exception as exc:
            if _is_missing_column_error(exc):
                raise
            if message_id:
                existing = (
                    self.client.table("agent_turn_outputs")
                    .select("*")
                    .eq("message_id", message_id)
                    .execute()
                )
                if existing.data:
                    return existing.data[0]
            response = self.client.table("agent_turn_outputs").insert(record).execute()
            return response.data[0] if response.data else record

    def save_turn_output(self, record: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return self._upsert_or_insert(record)
        except Exception as exc:
            if not _is_missing_column_error(exc):
                raise
            logger.warning(
                "Stage 2 columns not present in agent_turn_outputs yet; "
                "apply supabase/migrations/20261225_06_stage2_coaching_and_risk.sql. "
                "Persisting Stage 1 columns only."
            )
            base_record = {k: v for k, v in record.items() if k not in _STAGE2_COLUMNS}
            return self._upsert_or_insert(base_record)

    def attach_reply_evaluation(
        self,
        message_id: str,
        reply_evaluation: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        try:
            response = (
                self.client.table("agent_turn_outputs")
                .update({"reply_evaluation": reply_evaluation})
                .eq("message_id", message_id)
                .execute()
            )
            return response.data[0] if response.data else None
        except Exception as exc:
            if _is_missing_column_error(exc):
                logger.warning(
                    "reply_evaluation column missing in agent_turn_outputs; "
                    "apply supabase/migrations/20261225_06_stage2_coaching_and_risk.sql."
                )
                return None
            raise

    def list_for_session(self, session_id: str) -> List[Dict[str, Any]]:
        response = (
            self.client.table("agent_turn_outputs")
            .select("*")
            .eq("session_id", session_id)
            .order("turn_number")
            .execute()
        )
        return response.data or []

    def get_latest_for_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        rows = self.list_for_session(session_id)
        return rows[-1] if rows else None


turn_output_repo = TurnOutputRepository()
