"""
Cluster Manager DB Module
=========================

Drop-in replacement for ``cluster_manager.py`` that persists clusters in a
PostgreSQL database instead of the filesystem.

PostgreSQL schema (auto-created on first run)
----------------------------------------------
::

    domains    (id SERIAL PK, name TEXT UNIQUE, created_at TIMESTAMPTZ)
    categories (id SERIAL PK, domain_id FK, name TEXT, created_at TIMESTAMPTZ,
                UNIQUE(domain_id, name))
    documents  (id SERIAL PK, category_id FK, filename TEXT UNIQUE,
                document_name TEXT, scope_data JSONB, created_at TIMESTAMPTZ)

Environment variables (read from ``.env``)
------------------------------------------
- ``DB_HOST``     – default ``localhost``
- ``DB_PORT``     – default ``5432``
- ``DB_NAME``     – default ``tender_db``
- ``DB_USER``     – default ``tender_user``
- ``DB_PASSWORD`` – default ``prajwal@123``
- ``GOOGLE_API_KEY`` – required for LLM decisions
- ``LLM_MODEL``     – default ``gemini-2.5-pro``

Public API (same shape as the original ``cluster_manager.py``)
--------------------------------------------------------------
- ``ClusterManagerDB()``                        – constructor
- ``cm.add_json(json_path) → ClusterPlacement`` – main entry point
- ``cm.get_cluster_info() → dict``              – read the registry
- ``cm.rebuild_info() → dict``                  – rebuild registry from DB
- ``cm.list_documents() → list``                – flat list of all docs
- ``cm.remove_document(filename) → bool``        – delete a document
- ``cm.migrate_from_folder(clusters_root)``     – one-time import from disk

CLI usage::

    python cluster_manager_db.py add   path/to/scope.json
    python cluster_manager_db.py info
    python cluster_manager_db.py remove <filename>
    python cluster_manager_db.py migrate --clusters-dir ./Clusters
"""

import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv
from google import genai

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-pro")

DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", "5432")),
    "dbname":   os.getenv("DB_NAME", "tender_db"),
    "user":     os.getenv("DB_USER", "tender_user"),
    "password": os.getenv("DB_PASSWORD", "prajwal@123"),
}

# ── SQL Statements ────────────────────────────────────────────────────────────

_CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS domains (
    id         SERIAL PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS categories (
    id          SERIAL PRIMARY KEY,
    domain_id   INTEGER NOT NULL REFERENCES domains(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (domain_id, name)
);

CREATE TABLE IF NOT EXISTS documents (
    id            SERIAL PRIMARY KEY,
    category_id   INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
    filename      TEXT NOT NULL UNIQUE,
    document_name TEXT,
    scope_data    JSONB,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ClusterPlacement:
    """Result of placing a JSON file into a cluster."""
    success: bool
    document_name: str
    json_filename: str
    domain: str
    category: str
    destination_path: str               # kept for API compat (now "db:<domain>/<category>")
    action: str                         # EXISTING | NEW_CATEGORY | NEW_DOMAIN
    llm_reasoning: str = ""
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ── LLM Prompt (identical to the filesystem version) ─────────────────────────

CLUSTER_DECISION_PROMPT = """You are an expert document classification system.

You will receive:
1. CLUSTER_REGISTRY – a JSON listing every domain and its categories with
   document counts currently stored in the system.
2. NEW_DOCUMENT_INDUSTRY – the "industry" section from a new tender SCOPE JSON
   (contains domain, category, and optionally sub_category and description).

Use the "description" field (when present) as additional context to understand
what the document is actually about.  This helps you make a more accurate
placement decision beyond just matching domain/category labels.

Your task is to decide where the new document should be placed.

## DECISION OPTIONS
Return ONE of the following JSON responses:

### Option A – Place in an EXISTING domain + category
```
{
  "action": "EXISTING",
  "domain": "<exact existing domain name>",
  "category": "<exact existing category name>",
  "reasoning": "<1-2 sentences explaining why this is the right cluster>"
}
```

### Option B – Create a NEW CATEGORY under an existing domain
```
{
  "action": "NEW_CATEGORY",
  "domain": "<exact existing domain name>",
  "category": "<new category name in Title Case>",
  "reasoning": "<1-2 sentences explaining why a new category is needed>"
}
```

### Option C – Create a completely NEW DOMAIN (and its first category)
```
{
  "action": "NEW_DOMAIN",
  "domain": "<new domain name in Title Case>",
  "category": "<new category name in Title Case>",
  "reasoning": "<1-2 sentences explaining why a new domain is needed>"
}
```

## RULES
- **Prefer EXISTING clusters and Existing domain when the new document's domain and category are
  semantically equivalent** (e.g. "Solar Energy" ≈ "Solar Power Plant").
- Try to reuse existing domains if the new document fits reasonably well.
- Only choose NEW_CATEGORY when the domain clearly matches but no existing
  category covers the work type.
- Only choose NEW_DOMAIN when neither the domain nor any category is a
  reasonable match.
- Domain and category names must use Title Case (e.g. "Road Construction").
- Return ONLY the JSON object. No markdown fences, no commentary.
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_llm_json(raw: str) -> Dict[str, Any]:
    """Strip markdown fences and parse JSON from LLM output."""
    text = raw.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    return json.loads(text)


def _safe_folder_name(name: str) -> str:
    """Convert a human-readable name to a filesystem-safe folder name."""
    safe = re.sub(r'[<>:"/\\|?*]', '_', name)
    safe = safe.replace(' ', '_')
    safe = re.sub(r'_+', '_', safe).strip('_')
    return safe


# ── Cluster Manager (DB-backed) ──────────────────────────────────────────────

class ClusterManagerDB:
    """
    High-level manager that places SCOPE JSON files into domain / category
    clusters stored in PostgreSQL.

    Tables are auto-created on first instantiation.
    """

    def __init__(self, db_config: dict = None):
        self._db_config = db_config or DB_CONFIG
        self._conn = None
        self._llm_client = None
        self._ensure_tables()

    # ── DB helpers ────────────────────────────────────────────────────────────

    def _get_conn(self):
        """Return a live psycopg2 connection, reconnecting if necessary."""
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(**self._db_config)
            self._conn.autocommit = False
        return self._conn

    def _ensure_tables(self):
        """Create the schema tables if they don't exist."""
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(_CREATE_TABLES_SQL)
        conn.commit()
        print("  ✓ Database tables ensured.")

    def close(self):
        """Close the database connection explicitly."""
        if self._conn and not self._conn.closed:
            self._conn.close()

    # ── LLM client (lazy) ────────────────────────────────────────────────────

    def _get_llm_client(self):
        if self._llm_client is None:
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "GOOGLE_API_KEY env var is required for LLM cluster decisions."
                )
            self._llm_client = genai.Client(api_key=api_key)
        return self._llm_client

    # ── Internal: DB read helpers ─────────────────────────────────────────────

    def _get_or_create_domain(self, cur, domain_name: str) -> int:
        """Return domain id, creating if needed."""
        cur.execute("SELECT id FROM domains WHERE LOWER(name) = LOWER(%s)", (domain_name,))
        row = cur.fetchone()
        if row:
            return row[0]
        cur.execute(
            "INSERT INTO domains (name) VALUES (%s) RETURNING id",
            (domain_name,),
        )
        return cur.fetchone()[0]

    def _get_or_create_category(self, cur, domain_id: int, category_name: str) -> int:
        """Return category id, creating if needed."""
        cur.execute(
            "SELECT id FROM categories WHERE domain_id = %s AND LOWER(name) = LOWER(%s)",
            (domain_id, category_name),
        )
        row = cur.fetchone()
        if row:
            return row[0]
        cur.execute(
            "INSERT INTO categories (domain_id, name) VALUES (%s, %s) RETURNING id",
            (domain_id, category_name),
        )
        return cur.fetchone()[0]

    def _domain_exists(self, cur, domain_name: str) -> bool:
        cur.execute("SELECT 1 FROM domains WHERE LOWER(name) = LOWER(%s)", (domain_name,))
        return cur.fetchone() is not None

    def _category_exists(self, cur, domain_name: str, category_name: str) -> bool:
        cur.execute(
            """SELECT 1 FROM categories c
               JOIN domains d ON c.domain_id = d.id
               WHERE LOWER(d.name) = LOWER(%s) AND LOWER(c.name) = LOWER(%s)""",
            (domain_name, category_name),
        )
        return cur.fetchone() is not None

    # ── Public: read registry ─────────────────────────────────────────────────

    def get_cluster_info(self) -> Dict[str, Any]:
        """
        Return the cluster registry in the **same dict shape** as the
        original filesystem ``cluster_info.json``.
        """
        conn = self._get_conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT
                    d.id   AS domain_id,
                    d.name AS domain_name,
                    c.id   AS category_id,
                    c.name AS category_name,
                    COALESCE(doc.filename, NULL) AS filename
                FROM domains d
                LEFT JOIN categories c  ON c.domain_id = d.id
                LEFT JOIN documents doc ON doc.category_id = c.id
                ORDER BY d.name, c.name, doc.filename
            """)
            rows = cur.fetchall()

        # Build the dict
        domains_map: Dict[str, Dict] = {}
        for r in rows:
            dname = r["domain_name"]
            if dname not in domains_map:
                domains_map[dname] = {"name": dname, "categories": {}}
            if r["category_name"] is None:
                continue
            cname = r["category_name"]
            cats = domains_map[dname]["categories"]
            if cname not in cats:
                cats[cname] = {"name": cname, "document_count": 0, "documents": []}
            if r["filename"]:
                cats[cname]["documents"].append(r["filename"])
                cats[cname]["document_count"] = len(cats[cname]["documents"])

        total = 0
        domain_list = []
        for dom in domains_map.values():
            cat_list = list(dom["categories"].values())
            total += sum(c["document_count"] for c in cat_list)
            domain_list.append({"name": dom["name"], "categories": cat_list})

        return {
            "version": "1.0",
            "last_updated": datetime.now().isoformat(),
            "total_documents": total,
            "domains": domain_list,
        }

    # ── Public: rebuild (no-op conceptually, but reconstructs the info) ───────

    def rebuild_info(self) -> Dict[str, Any]:
        """
        Return the registry rebuilt from the database.
        (The DB *is* the source of truth, so this just returns
        ``get_cluster_info()`` and prints a summary.)
        """
        info = self.get_cluster_info()
        print(
            f"✓ Rebuilt cluster info from DB — {info['total_documents']} documents "
            f"across {len(info['domains'])} domains"
        )
        return info

    # ── Public: add a JSON ────────────────────────────────────────────────────

    def add_json(self, json_path: Path | str) -> ClusterPlacement:
        """
        Place a SCOPE JSON file into the correct cluster (in the DB).

        Args:
            json_path: Path to the SCOPE JSON file.

        Returns:
            ClusterPlacement with placement details.
        """
        json_path = Path(json_path)
        if not json_path.exists():
            return ClusterPlacement(
                success=False,
                document_name="",
                json_filename=json_path.name,
                domain="",
                category="",
                destination_path="",
                action="ERROR",
                error=f"File not found: {json_path}",
            )

        # ── 1. Load the JSON ─────────────────────────────────────────────────
        try:
            scope_data = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            return ClusterPlacement(
                success=False,
                document_name="",
                json_filename=json_path.name,
                domain="",
                category="",
                destination_path="",
                action="ERROR",
                error=f"Failed to read JSON: {exc}",
            )

        document_name = scope_data.get(
            "document_name",
            scope_data.get("SCOPE", {}).get("document_id", json_path.stem),
        )

        # Support both top-level { "SCOPE": { "industry": ... } }
        # and nested  { "scope": { "SCOPE": { "industry": ... } } }
        if "SCOPE" in scope_data:
            scope_block = scope_data["SCOPE"]
        elif "scope" in scope_data and isinstance(scope_data["scope"], dict):
            scope_block = scope_data["scope"].get("SCOPE", scope_data["scope"])
        else:
            scope_block = scope_data
        industry = scope_block.get("industry", {})

        if not industry:
            return ClusterPlacement(
                success=False,
                document_name=document_name,
                json_filename=json_path.name,
                domain="",
                category="",
                destination_path="",
                action="ERROR",
                error="JSON has no 'industry' section — cannot determine cluster.",
            )

        # ── 2. Read the cluster registry ──────────────────────────────────────
        info = self.get_cluster_info()

        # ── 3. Decide where to place ─────────────────────────────────────────
        if not info["domains"]:
            # First document ever
            domain = industry.get("domain", "Uncategorized")
            category = industry.get("category", "General")
            action = "NEW_DOMAIN"
            reasoning = "First document in the system — created initial domain and category."
            print(f"  ℹ No existing clusters — creating first domain: {domain} / {category}")
        else:
            decision = self._ask_llm_for_placement(info, industry)
            domain = decision["domain"]
            category = decision["category"]
            action = decision["action"]
            reasoning = decision.get("reasoning", "")
            print(f"  LLM decision: {action} → {domain} / {category}")
            print(f"  Reasoning: {reasoning}")

        # ── 3.5. Inject cluster_info into scope_data ─────────────────────────
        scope_data["cluster_info"] = {
            "domain": domain,
            "category": category,
            "action": action,
            "reasoning": reasoning,
            "placed_at": datetime.now().isoformat(),
        }

        # ── 4. Insert into database ───────────────────────────────────────────
        conn = self._get_conn()
        try:
            with conn.cursor() as cur:
                domain_id = self._get_or_create_domain(cur, domain)
                category_id = self._get_or_create_category(cur, domain_id, category)

                # Handle filename collisions
                filename = json_path.name
                cur.execute("SELECT 1 FROM documents WHERE filename = %s", (filename,))
                if cur.fetchone():
                    stem = json_path.stem
                    suffix = json_path.suffix
                    counter = 1
                    while True:
                        filename = f"{stem}_{counter}{suffix}"
                        cur.execute("SELECT 1 FROM documents WHERE filename = %s", (filename,))
                        if not cur.fetchone():
                            break
                        counter += 1

                cur.execute(
                    """INSERT INTO documents (category_id, filename, document_name, scope_data)
                       VALUES (%s, %s, %s, %s)""",
                    (
                        category_id,
                        filename,
                        document_name,
                        json.dumps(scope_data, ensure_ascii=False),
                    ),
                )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            return ClusterPlacement(
                success=False,
                document_name=document_name,
                json_filename=json_path.name,
                domain=domain,
                category=category,
                destination_path="",
                action=action,
                error=f"DB insert failed: {exc}",
            )

        dest_label = f"db:{domain}/{category}/{filename}"
        print(f"  ✓ Stored → {dest_label}")

        # Print updated totals
        updated_info = self.get_cluster_info()
        print(
            f"  ✓ Updated DB registry "
            f"({updated_info['total_documents']} total documents)"
        )

        return ClusterPlacement(
            success=True,
            document_name=document_name,
            json_filename=filename,
            domain=domain,
            category=category,
            destination_path=dest_label,
            action=action,
            llm_reasoning=reasoning,
        )

    # ── LLM placement decision ────────────────────────────────────────────────

    def _ask_llm_for_placement(
        self,
        info: Dict[str, Any],
        industry: Dict[str, str],
    ) -> Dict[str, str]:
        """
        Call the LLM with the cluster registry and the new document's
        industry section.  Returns a dict with keys:
            action, domain, category, reasoning
        """
        registry_view = self._build_registry_summary(info)

        prompt = f"""{CLUSTER_DECISION_PROMPT}

## CLUSTER_REGISTRY
{json.dumps(registry_view, indent=2)}

## NEW_DOCUMENT_INDUSTRY
{json.dumps(industry, indent=2)}
"""

        client = self._get_llm_client()
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )
        raw = response.text.strip()

        try:
            decision = _parse_llm_json(raw)
        except json.JSONDecodeError:
            print("  ⚠ LLM returned invalid JSON, falling back to document's own labels.")
            decision = {
                "action": "NEW_DOMAIN",
                "domain": industry.get("domain", "Uncategorized"),
                "category": industry.get("category", "General"),
                "reasoning": "LLM response was unparseable; used document labels directly.",
            }

        for key in ("action", "domain", "category"):
            if key not in decision:
                decision.setdefault("action", "NEW_DOMAIN")
                decision.setdefault("domain", industry.get("domain", "Uncategorized"))
                decision.setdefault("category", industry.get("category", "General"))
                decision.setdefault("reasoning", "Missing keys in LLM response; used defaults.")
                break

        if decision["action"] not in ("EXISTING", "NEW_CATEGORY", "NEW_DOMAIN"):
            decision["action"] = "NEW_DOMAIN"
            decision["reasoning"] = (
                f"Invalid action '{decision['action']}' — defaulted to NEW_DOMAIN. "
                + decision.get("reasoning", "")
            )

        return decision

    @staticmethod
    def _build_registry_summary(info: Dict[str, Any]) -> Dict[str, Any]:
        summary = {
            "total_documents": info.get("total_documents", 0),
            "domains": [],
        }
        for domain in info.get("domains", []):
            d = {
                "name": domain["name"],
                "categories": [
                    {
                        "name": cat["name"],
                        "document_count": cat.get("document_count", 0),
                    }
                    for cat in domain.get("categories", [])
                ],
            }
            summary["domains"].append(d)
        return summary

    # ── Utility: list all documents ───────────────────────────────────────────

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return a flat list of all documents with their cluster info."""
        conn = self._get_conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("""
                SELECT
                    d.name  AS domain,
                    c.name  AS category,
                    doc.filename,
                    doc.document_name
                FROM documents doc
                JOIN categories c ON doc.category_id = c.id
                JOIN domains d    ON c.domain_id = d.id
                ORDER BY d.name, c.name, doc.filename
            """)
            rows = cur.fetchall()
        return [dict(r) for r in rows]

    # ── Utility: get a single document's scope_data ───────────────────────────

    def get_document_cluster_info(self, filename: str) -> Optional[Dict[str, str]]:
        """
        Look up the domain and category for a document by its filename,
        using the DB table joins (not the JSONB).  Returns a dict with
        keys ``domain``, ``category``, or ``None`` if not found.
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """SELECT d.name AS domain, c.name AS category
                   FROM documents doc
                   JOIN categories c ON doc.category_id = c.id
                   JOIN domains d    ON c.domain_id = d.id
                   WHERE doc.filename = %s
                   LIMIT 1""",
                (filename,),
            )
            row = cur.fetchone()
        if row:
            return {"domain": row[0], "category": row[1]}
        return None

    def get_document_data(self, filename: str) -> Optional[Dict[str, Any]]:
        """Return the stored scope_data JSON for a given filename, or None."""
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT scope_data FROM documents WHERE filename = %s",
                (filename,),
            )
            row = cur.fetchone()
        return row[0] if row else None

    def get_document_by_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Return the stored scope_data JSON for a given SCOPE.document_id.
        Queries the JSONB column directly.
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                """SELECT scope_data FROM documents
                   WHERE scope_data->'SCOPE'->>'document_id' = %s
                   LIMIT 1""",
                (document_id,),
            )
            row = cur.fetchone()
        return row[0] if row else None

    def get_documents_in_cluster(
        self, domain_name: str, category_name: str
    ) -> List[Dict[str, Any]]:
        """
        Return all documents (filename + scope_data) belonging to a
        given domain / category.
        """
        conn = self._get_conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """SELECT doc.filename, doc.document_name, doc.scope_data
                   FROM documents doc
                   JOIN categories c ON doc.category_id = c.id
                   JOIN domains d    ON c.domain_id = d.id
                   WHERE LOWER(d.name) = LOWER(%s)
                     AND LOWER(c.name) = LOWER(%s)
                   ORDER BY doc.filename""",
                (domain_name, category_name),
            )
            return [dict(r) for r in cur.fetchall()]

    def get_documents_in_domain(
        self, domain_name: str, exclude_category: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Return all documents in a domain, optionally excluding one category.
        Each row contains filename, document_name, category (name), and scope_data.
        """
        conn = self._get_conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if exclude_category:
                cur.execute(
                    """SELECT doc.filename, doc.document_name,
                              c.name AS category, doc.scope_data
                       FROM documents doc
                       JOIN categories c ON doc.category_id = c.id
                       JOIN domains d    ON c.domain_id = d.id
                       WHERE LOWER(d.name) = LOWER(%s)
                         AND LOWER(c.name) != LOWER(%s)
                       ORDER BY c.name, doc.filename""",
                    (domain_name, exclude_category),
                )
            else:
                cur.execute(
                    """SELECT doc.filename, doc.document_name,
                              c.name AS category, doc.scope_data
                       FROM documents doc
                       JOIN categories c ON doc.category_id = c.id
                       JOIN domains d    ON c.domain_id = d.id
                       WHERE LOWER(d.name) = LOWER(%s)
                       ORDER BY c.name, doc.filename""",
                    (domain_name,),
                )
            return [dict(r) for r in cur.fetchall()]

    def get_all_documents_with_data(
        self, exclude_domain: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Return every document in the DB with scope_data, optionally
        excluding one domain.  Each row contains filename, document_name,
        domain (name), category (name), and scope_data.
        """
        conn = self._get_conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if exclude_domain:
                cur.execute(
                    """SELECT doc.filename, doc.document_name,
                              d.name AS domain, c.name AS category,
                              doc.scope_data
                       FROM documents doc
                       JOIN categories c ON doc.category_id = c.id
                       JOIN domains d    ON c.domain_id = d.id
                       WHERE LOWER(d.name) != LOWER(%s)
                       ORDER BY d.name, c.name, doc.filename""",
                    (exclude_domain,),
                )
            else:
                cur.execute(
                    """SELECT doc.filename, doc.document_name,
                              d.name AS domain, c.name AS category,
                              doc.scope_data
                       FROM documents doc
                       JOIN categories c ON doc.category_id = c.id
                       JOIN domains d    ON c.domain_id = d.id
                       ORDER BY d.name, c.name, doc.filename"""
                )
            return [dict(r) for r in cur.fetchall()]

    # ── Utility: remove a document ────────────────────────────────────────────

    def remove_document(self, json_filename: str) -> bool:
        """
        Remove a document from the DB.  Empty categories and domains are
        cleaned up automatically thanks to ON DELETE CASCADE + the checks
        below.

        Returns True if found and removed.
        """
        conn = self._get_conn()
        try:
            with conn.cursor() as cur:
                # Find the document + its category and domain ids
                cur.execute(
                    """SELECT doc.id, doc.category_id, c.domain_id
                       FROM documents doc
                       JOIN categories c ON doc.category_id = c.id
                       WHERE doc.filename = %s""",
                    (json_filename,),
                )
                row = cur.fetchone()
                if not row:
                    return False

                doc_id, category_id, domain_id = row

                # Delete the document
                cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
                print(f"  ✓ Deleted document '{json_filename}' from DB")

                # Clean up empty category
                cur.execute(
                    "SELECT COUNT(*) FROM documents WHERE category_id = %s",
                    (category_id,),
                )
                if cur.fetchone()[0] == 0:
                    cur.execute("DELETE FROM categories WHERE id = %s", (category_id,))
                    print(f"  ✓ Removed empty category (id={category_id})")

                # Clean up empty domain
                cur.execute(
                    "SELECT COUNT(*) FROM categories WHERE domain_id = %s",
                    (domain_id,),
                )
                if cur.fetchone()[0] == 0:
                    cur.execute("DELETE FROM domains WHERE id = %s", (domain_id,))
                    print(f"  ✓ Removed empty domain (id={domain_id})")

            conn.commit()
            return True
        except Exception as exc:
            conn.rollback()
            print(f"  ✗ Error removing document: {exc}")
            return False

    # ── Migration: import from existing Clusters folder ───────────────────────

    def migrate_from_folder(self, clusters_root: Path | str) -> Dict[str, Any]:
        """
        One-time migration: walk an existing ``Clusters/`` folder hierarchy
        and insert every JSON document into the database.

        Returns the cluster_info dict after migration.
        """
        clusters_root = Path(clusters_root)
        if not clusters_root.exists():
            print(f"  ✗ Clusters folder not found: {clusters_root}")
            return self.get_cluster_info()

        count = 0
        conn = self._get_conn()
        try:
            with conn.cursor() as cur:
                for domain_dir in sorted(clusters_root.iterdir()):
                    if not domain_dir.is_dir() or domain_dir.name.startswith("."):
                        continue
                    if domain_dir.name == "cluster_info.json":
                        continue

                    domain_name = domain_dir.name.replace("_", " ")

                    for cat_dir in sorted(domain_dir.iterdir()):
                        if not cat_dir.is_dir():
                            continue
                        cat_name = cat_dir.name.replace("_", " ")

                        domain_id = self._get_or_create_domain(cur, domain_name)
                        category_id = self._get_or_create_category(cur, domain_id, cat_name)

                        for json_file in sorted(cat_dir.glob("*.json")):
                            # Skip if already in DB
                            cur.execute(
                                "SELECT 1 FROM documents WHERE filename = %s",
                                (json_file.name,),
                            )
                            if cur.fetchone():
                                print(f"  ⏭ Skipped (already exists): {json_file.name}")
                                continue

                            try:
                                data = json.loads(json_file.read_text(encoding="utf-8"))
                            except (json.JSONDecodeError, OSError) as exc:
                                print(f"  ⚠ Skipped {json_file.name}: {exc}")
                                continue

                            doc_name = data.get(
                                "document_name",
                                data.get("SCOPE", {}).get("document_id", json_file.stem),
                            )

                            cur.execute(
                                """INSERT INTO documents
                                   (category_id, filename, document_name, scope_data)
                                   VALUES (%s, %s, %s, %s)""",
                                (
                                    category_id,
                                    json_file.name,
                                    doc_name,
                                    json.dumps(data, ensure_ascii=False),
                                ),
                            )
                            count += 1
                            print(f"  ✓ Migrated: {domain_name} / {cat_name} / {json_file.name}")

            conn.commit()
        except Exception as exc:
            conn.rollback()
            print(f"  ✗ Migration failed: {exc}")
            raise

        print(f"\n✓ Migration complete — {count} documents imported.")
        return self.get_cluster_info()


# ── Convenience function ──────────────────────────────────────────────────────

def add_to_cluster(json_path: str | Path) -> ClusterPlacement:
    """
    One-liner to add a SCOPE JSON to the DB-backed cluster.

    Args:
        json_path: Path to the scope JSON file.

    Returns:
        ClusterPlacement with all placement details.
    """
    cm = ClusterManagerDB()
    try:
        return cm.add_json(json_path)
    finally:
        cm.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

def _print_info(info: Dict[str, Any]) -> None:
    """Pretty-print the cluster registry."""
    print(f"\n{'=' * 60}")
    print("CLUSTER REGISTRY  (PostgreSQL)")
    print(f"{'=' * 60}")
    print(f"  Total documents : {info.get('total_documents', 0)}")
    print(f"  Last updated    : {info.get('last_updated', 'N/A')}")
    print()

    for domain in info.get("domains", []):
        total_in_domain = sum(
            c.get("document_count", 0) for c in domain.get("categories", [])
        )
        print(f"  📁 {domain['name']}  ({total_in_domain} documents)")
        for cat in domain.get("categories", []):
            print(f"      📂 {cat['name']}  ({cat.get('document_count', 0)} documents)")
            for doc in cat.get("documents", []):
                print(f"          📄 {doc}")
    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Cluster Manager DB — place SCOPE JSONs into PostgreSQL clusters"
    )
    sub = parser.add_subparsers(dest="command", help="Sub-command")

    # ── add ───────────────────────────────────────────────────────────────────
    add_p = sub.add_parser("add", help="Add a SCOPE JSON to the cluster")
    add_p.add_argument("json_path", type=str, help="Path to the SCOPE JSON file")

    # ── info ──────────────────────────────────────────────────────────────────
    sub.add_parser("info", help="Show the cluster registry from DB")

    # ── remove ────────────────────────────────────────────────────────────────
    rm_p = sub.add_parser("remove", help="Remove a document from the cluster")
    rm_p.add_argument("filename", type=str, help="JSON filename to remove")

    # ── migrate ───────────────────────────────────────────────────────────────
    mig_p = sub.add_parser(
        "migrate",
        help="One-time import from existing Clusters folder into DB",
    )
    mig_p.add_argument(
        "--clusters-dir",
        type=str,
        default="./Clusters",
        help="Root of the Clusters folder (default: ./Clusters)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    cm = ClusterManagerDB()

    try:
        if args.command == "add":
            print(f"\n🔄 Adding {args.json_path} to clusters (DB) …\n")
            placement = cm.add_json(Path(args.json_path))
            if placement.success:
                print(f"\n✅ Placed in: {placement.domain} / {placement.category}")
                print(f"   Action  : {placement.action}")
                print(f"   Stored  : {placement.destination_path}")
                if placement.llm_reasoning:
                    print(f"   Reason  : {placement.llm_reasoning}")
            else:
                print(f"\n❌ Failed: {placement.error}")
                sys.exit(1)

        elif args.command == "info":
            info = cm.get_cluster_info()
            _print_info(info)

        elif args.command == "remove":
            ok = cm.remove_document(args.filename)
            if ok:
                print(f"✅ Removed {args.filename}")
            else:
                print(f"❌ {args.filename} not found in any cluster")
                sys.exit(1)

        elif args.command == "migrate":
            print(f"\n🔄 Migrating from {args.clusters_dir} → PostgreSQL …\n")
            info = cm.migrate_from_folder(Path(args.clusters_dir))
            _print_info(info)

    finally:
        cm.close()
