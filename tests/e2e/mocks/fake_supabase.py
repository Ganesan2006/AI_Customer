"""In-memory stand-in for the raw Supabase client. TEST DOUBLE: no real database is contacted.

It sits below `backend.app.supabase_client.client`, so the real repositories, the real
retry wrapper and the real query chains all run. The table definitions mirror
`supabase/migrations/*.sql`: unknown columns, missing NOT NULL values, CHECK violations,
duplicate keys and broken foreign keys raise errors, and deletes cascade.

Known differences from real Postgres: row level security, triggers and network failures are
not modelled, and NUL characters (\\u0000) are accepted although Postgres text columns reject them.
"""

import copy
import threading
from collections import defaultdict
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional


class FakePostgrestError(Exception):
    """Raised where real PostgREST would reject the request."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _one_of(*allowed: str) -> Callable[[Any], bool]:
    return lambda value: value in allowed


# defaults: column -> value (or callable). required: NOT NULL without a default.
SCHEMA: Dict[str, Dict[str, Any]] = {
    "products": {
        "pk": "product_id",
        "columns": {"product_id", "product_name", "product_description", "product_category", "created_at"},
        "required": {"product_id", "product_name", "product_description", "product_category"},
        "defaults": {"created_at": _now},
        "unique": [("product_name",)],
        "checks": {},
        "foreign_keys": {},
    },
    "sessions": {
        "pk": "session_id",
        "columns": {
            "session_id", "interaction_mode", "product_name", "product_context", "customer_scenario",
            "persona", "emotional_progression", "replay_transcript", "status", "created_at", "updated_at",
            "deleted_at", "updated_by", "conversation_summary", "summary_through_message_id",
        },
        "required": {"session_id", "interaction_mode", "product_name", "customer_scenario"},
        "defaults": {
            "persona": "Patient", "status": "active", "created_at": _now, "updated_at": _now,
            "conversation_summary": "",
        },
        "unique": [],
        "checks": {
            "interaction_mode": _one_of("simulator", "manual", "replay"),
            "status": _one_of("active", "completed", "archived"),
        },
        "foreign_keys": {},
    },
    "messages": {
        "pk": "message_id",
        "columns": {"message_id", "session_id", "sender", "message_text", "timestamp", "deleted_at", "edit_count"},
        "required": {"message_id", "session_id", "sender", "message_text"},
        "defaults": {"timestamp": _now, "edit_count": 0},
        "unique": [],
        "checks": {"sender": _one_of("customer", "employee", "system")},
        "foreign_keys": {"session_id": "sessions"},
    },
    "knowledge_documents": {
        "pk": "document_id",
        "columns": {
            "document_id", "filename", "file_type", "storage_path", "upload_time", "processing_status",
            "deleted_at", "version", "uploaded_by",
        },
        "required": {"document_id", "filename", "file_type"},
        "defaults": {"upload_time": _now, "processing_status": "pending", "version": 1, "uploaded_by": "system"},
        "unique": [],
        "checks": {"processing_status": _one_of("pending", "processing", "indexed", "failed")},
        "foreign_keys": {},
    },
    "coaching_reports": {
        "pk": "report_id",
        "columns": {
            "report_id", "session_id", "conversation_summary", "customer_sentiment", "evaluation_score",
            "employee_evaluation", "strengths", "areas_for_improvement", "recommendations",
            "recommended_replies", "created_at",
            "quality_breakdown", "per_turn_sentiment", "escalation_moments",
        },
        "required": {"report_id", "session_id", "conversation_summary", "evaluation_score"},
        "defaults": {
            "strengths": list, "areas_for_improvement": list, "recommendations": list,
            "recommended_replies": list, "created_at": _now,
            "quality_breakdown": dict, "per_turn_sentiment": list,
            "escalation_moments": list,
        },
        "unique": [("session_id",)],
        "checks": {"evaluation_score": lambda v: isinstance(v, int) and 0 <= v <= 100},
        "foreign_keys": {"session_id": "sessions"},
    },
    "agent_turn_outputs": {
        "pk": "message_id",
        "columns": {
            "message_id", "session_id", "turn_number", "customer_simulation", "turn_analysis",
            "knowledge_recommendation", "created_at", "coaching_suggestion", "escalation_risk",
            "reply_evaluation", "agent_statuses", "token_usage", "shared_memory",
        },
        "required": {"message_id", "session_id", "turn_number", "turn_analysis", "knowledge_recommendation"},
        "defaults": {"created_at": _now},
        "unique": [("session_id", "turn_number")],
        "checks": {"turn_number": lambda v: isinstance(v, int) and v > 0},
        "foreign_keys": {"message_id": "messages", "session_id": "sessions"},
    },
}

# Same three rows as supabase/migrations/20261123_01_initial_schema.sql.
SEED_PRODUCTS = [
    {
        "product_id": "PRD-01",
        "product_name": "AeroSound Pro ANC Headphones",
        "product_description": (
            "Wireless Bluetooth 5.3 over-ear headphones with Hybrid Active Noise Cancellation "
            "and 1-year hardware warranty."
        ),
        "product_category": "Audio Hardware",
    },
    {
        "product_id": "PRD-02",
        "product_name": "PulseWatch S4 Smartwatch",
        "product_description": "AMOLED fitness smartwatch with 5ATM water resistance and 10-day battery life.",
        "product_category": "Wearables",
    },
    {
        "product_id": "PRD-03",
        "product_name": "CloudDesk CRM Pro Subscription",
        "product_description": "Enterprise multi-seat SaaS subscription with SSO, API access, and 99.9% SLA.",
        "product_category": "SaaS Software",
    },
]


class _Query:
    def __init__(self, db: "FakeSupabase", table: str):
        self._db = db
        self._table = table
        self._action: Optional[str] = None
        self._payload: Any = None
        self._on_conflict: Optional[str] = None
        self._filters: List[tuple] = []
        self._order: List[tuple] = []
        self._limit: Optional[int] = None

    def _start(self, action: str, payload: Any = None) -> "_Query":
        self._action, self._payload = action, copy.deepcopy(payload)
        return self

    def select(self, columns: str = "*") -> "_Query":
        return self._start("select", columns)

    def insert(self, record: Any) -> "_Query":
        return self._start("insert", record)

    def update(self, values: Dict[str, Any]) -> "_Query":
        return self._start("update", values)

    def upsert(self, record: Any, on_conflict: Optional[str] = None) -> "_Query":
        self._on_conflict = on_conflict
        return self._start("upsert", record)

    def delete(self) -> "_Query":
        return self._start("delete")

    def eq(self, column: str, value: Any) -> "_Query":
        self._db.require_columns(self._table, [column])
        self._filters.append((column, value))
        return self

    def order(self, column: str, desc: bool = False) -> "_Query":
        self._db.require_columns(self._table, [column])
        self._order.append((column, desc))
        return self

    def limit(self, count: int) -> "_Query":
        self._limit = count
        return self

    def execute(self) -> SimpleNamespace:
        return SimpleNamespace(data=copy.deepcopy(self._db.run(self)))


class _Bucket:
    def __init__(self, files: Dict[str, bytes]):
        self._files = files

    def upload(self, path: str, data: bytes, options: Optional[dict] = None) -> Dict[str, str]:
        if path in self._files:
            raise FakePostgrestError("409", f"storage object '{path}' already exists")
        self._files[path] = bytes(data)
        return {"path": path}

    def download(self, path: str) -> bytes:
        if path not in self._files:
            raise FakePostgrestError("404", f"storage object '{path}' not found")
        return self._files[path]

    def remove(self, paths: List[str]) -> List[Dict[str, str]]:
        return [{"name": p} for p in paths if self._files.pop(p, None) is not None]

    def list(self, prefix: str = "") -> List[Dict[str, str]]:
        return [{"name": p} for p in sorted(self._files) if p.startswith(prefix)]

    def create_signed_url(self, path: str, expires_in: int) -> Dict[str, str]:
        self.download(path)
        return {"signedURL": f"http://storage.test/{path}?expires_in={expires_in}"}


class FakeSupabase:
    """One isolated database per test."""

    def __init__(self, seed_products: bool = True):
        self._lock = threading.RLock()
        self.tables: Dict[str, List[Dict[str, Any]]] = {name: [] for name in SCHEMA}
        self.buckets: Dict[str, Dict[str, bytes]] = defaultdict(dict)
        self.storage = SimpleNamespace(from_=lambda bucket: _Bucket(self.buckets[bucket]))
        if seed_products:
            for product in SEED_PRODUCTS:
                self.table("products").insert(product).execute()

    def table(self, name: str) -> _Query:
        if name not in SCHEMA:
            raise FakePostgrestError("42P01", f'relation "public.{name}" does not exist')
        return _Query(self, name)

    @staticmethod
    def require_columns(table: str, columns: Any) -> None:
        for column in columns:
            if column not in SCHEMA[table]["columns"]:
                raise FakePostgrestError("42703", f"column {table}.{column} does not exist")

    def _validate(self, table: str, row: Dict[str, Any], ignore: Optional[Dict[str, Any]] = None) -> None:
        spec = SCHEMA[table]
        for column in spec["required"]:
            if row.get(column) is None:
                raise FakePostgrestError("23502", f'null value in column "{column}" of {table}')
        for column, check in spec["checks"].items():
            if not check(row.get(column)):
                raise FakePostgrestError("23514", f"check constraint failed on {table}.{column}: {row.get(column)!r}")
        for column, parent in spec["foreign_keys"].items():
            if not any(p[SCHEMA[parent]["pk"]] == row[column] for p in self.tables[parent]):
                raise FakePostgrestError("23503", f"{table}.{column}={row[column]!r} is not present in {parent}")
        for key in [(spec["pk"],), *spec["unique"]]:
            for other in self.tables[table]:
                if other is not ignore and all(other[c] == row[c] for c in key):
                    raise FakePostgrestError("23505", f"duplicate key value violates unique constraint on {table}{key}")

    def _insert(self, table: str, record: Dict[str, Any]) -> Dict[str, Any]:
        spec = SCHEMA[table]
        self.require_columns(table, record)
        row = {column: None for column in spec["columns"]}
        for column, default in spec["defaults"].items():
            row[column] = default() if callable(default) else default
        row.update(record)
        self._validate(table, row)
        self.tables[table].append(row)
        return row

    def _update(self, table: str, row: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
        self.require_columns(table, values)
        self._validate(table, {**row, **values}, ignore=row)
        row.update(values)
        return row

    def _delete(self, table: str, row: Dict[str, Any]) -> None:
        self.tables[table][:] = [r for r in self.tables[table] if r is not row]
        key = row[SCHEMA[table]["pk"]]
        for child, spec in SCHEMA.items():
            for column, parent in spec["foreign_keys"].items():
                if parent == table:
                    for child_row in [r for r in self.tables[child] if r[column] == key]:
                        self._delete(child, child_row)

    def run(self, q: _Query) -> List[Dict[str, Any]]:
        table, spec = q._table, SCHEMA[q._table]
        with self._lock:
            if q._action in {"insert", "upsert"}:
                records = q._payload if isinstance(q._payload, list) else [q._payload]
                if q._action == "insert":
                    return [self._insert(table, record) for record in records]
                conflict = q._on_conflict or spec["pk"]
                saved = []
                for record in records:
                    existing = next((r for r in self.tables[table] if r[conflict] == record.get(conflict)), None)
                    saved.append(self._update(table, existing, record) if existing else self._insert(table, record))
                return saved

            rows = [r for r in self.tables[table] if all(r[c] == v for c, v in q._filters)]
            if q._action in {"update", "delete"} and not q._filters:
                raise FakePostgrestError("21000", f"{q._action} on {table} requires a filter")
            if q._action == "update":
                return [self._update(table, row, q._payload) for row in rows]
            if q._action == "delete":
                for row in rows:
                    self._delete(table, row)
                return rows
            if q._action != "select":
                raise AssertionError("query executed without select/insert/update/upsert/delete")

            for column, desc in reversed(q._order):
                rows.sort(key=lambda r: r[column], reverse=desc)
            rows = rows[: q._limit] if q._limit is not None else rows
            if q._payload.strip() == "*":
                return rows
            columns = [c.strip() for c in q._payload.split(",")]
            self.require_columns(table, columns)
            return [{c: r[c] for c in columns} for r in rows]
