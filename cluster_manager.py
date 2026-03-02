"""
Cluster Manager Module
======================

Manages a hierarchical cluster folder system organised by **domain → category**.
Each incoming SCOPE JSON (produced by ``category_extractor.py``) is placed into
the right cluster, and a central ``cluster_info.json`` registry is kept in sync.

Folder layout
-------------
::

    Clusters/
    ├── cluster_info.json          ← registry of all domains / categories
    ├── Energy/
    │   ├── Solar_Power_Plant/
    │   │   ├── tender_a_scope.json
    │   │   └── tender_b_scope.json
    │   └── Wind_Energy/
    │       └── tender_c_scope.json
    └── Infrastructure/
        └── Road_Construction/
            └── tender_d_scope.json

LLM decision flow
------------------
When a new JSON arrives the manager:

1. Reads ``cluster_info.json`` (creates it if absent).
2. Extracts the ``industry`` block from the JSON.
3. If the registry is empty → creates a new domain + category directly.
4. Otherwise, calls the Gemini LLM with the registry contents **and** the
   new document's industry data and asks it to decide:
   - ``EXISTING``  – place in an existing domain + category
   - ``NEW_CATEGORY`` – add a new category under an existing domain
   - ``NEW_DOMAIN``   – create a brand-new domain (+ its first category)
5. Copies / moves the JSON file into the resolved folder.
6. Updates ``cluster_info.json``.

Public API
----------
- ``ClusterManager(clusters_root)``        – constructor
- ``cm.add_json(json_path) → ClusterPlacement`` – main entry point
- ``cm.get_cluster_info() → dict``         – read the registry
- ``cm.rebuild_info()``                    – rebuild registry from disk

CLI usage::

    python cluster_manager.py path/to/scope.json
    python cluster_manager.py path/to/scope.json --clusters-dir ./MyClusters
"""

import os
import sys
import json
import shutil
import re
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.resolve()
DEFAULT_CLUSTERS_DIR = BASE_DIR / "Clusters"
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-pro")

CLUSTER_INFO_FILENAME = "cluster_info.json"


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ClusterPlacement:
    """Result of placing a JSON file into a cluster."""
    success: bool
    document_name: str
    json_filename: str
    domain: str
    category: str
    destination_path: str
    action: str                         # EXISTING | NEW_CATEGORY | NEW_DOMAIN
    llm_reasoning: str = ""
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ── LLM Prompt ────────────────────────────────────────────────────────────────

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

def _safe_folder_name(name: str) -> str:
    """Convert a human-readable name to a filesystem-safe folder name."""
    # Replace spaces and special chars with underscores
    safe = re.sub(r'[<>:"/\\|?*]', '_', name)
    safe = safe.replace(' ', '_')
    # Collapse multiple underscores
    safe = re.sub(r'_+', '_', safe).strip('_')
    return safe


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


# ── Cluster Info Manager ─────────────────────────────────────────────────────

def _empty_cluster_info() -> Dict[str, Any]:
    return {
        "version": "1.0",
        "last_updated": datetime.now().isoformat(),
        "total_documents": 0,
        "domains": [],
    }


def _read_cluster_info(info_path: Path) -> Dict[str, Any]:
    if info_path.exists():
        return json.loads(info_path.read_text(encoding="utf-8"))
    return _empty_cluster_info()


def _write_cluster_info(info_path: Path, info: Dict[str, Any]) -> None:
    info["last_updated"] = datetime.now().isoformat()
    info_path.write_text(
        json.dumps(info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _find_domain(info: Dict, domain_name: str) -> Optional[Dict]:
    for d in info.get("domains", []):
        if d["name"].lower() == domain_name.lower():
            return d
    return None


def _find_category(domain_dict: Dict, category_name: str) -> Optional[Dict]:
    for c in domain_dict.get("categories", []):
        if c["name"].lower() == category_name.lower():
            return c
    return None


def _add_document_to_info(
    info: Dict,
    domain_name: str,
    category_name: str,
    json_filename: str,
) -> Dict:
    """
    Register a document in cluster_info.  Creates domain / category dicts
    if they don't exist yet.  Returns the updated info dict.
    """
    domain = _find_domain(info, domain_name)
    if domain is None:
        domain = {"name": domain_name, "categories": []}
        info["domains"].append(domain)

    category = _find_category(domain, category_name)
    if category is None:
        category = {
            "name": category_name,
            "document_count": 0,
            "documents": [],
        }
        domain["categories"].append(category)

    # Avoid duplicates
    if json_filename not in category["documents"]:
        category["documents"].append(json_filename)
        category["document_count"] = len(category["documents"])
        info["total_documents"] = sum(
            cat["document_count"]
            for dom in info["domains"]
            for cat in dom["categories"]
        )
    return info


# ── Cluster Manager ──────────────────────────────────────────────────────────

class ClusterManager:
    """
    High-level manager that places SCOPE JSON files into the cluster
    hierarchy and keeps ``cluster_info.json`` in sync.
    """

    def __init__(self, clusters_root: Path = None):
        self.clusters_root = Path(clusters_root or DEFAULT_CLUSTERS_DIR)
        self.clusters_root.mkdir(parents=True, exist_ok=True)
        self.info_path = self.clusters_root / CLUSTER_INFO_FILENAME
        self._llm_client = None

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

    # ── Public: read registry ─────────────────────────────────────────────────

    def get_cluster_info(self) -> Dict[str, Any]:
        """Return the current cluster registry as a dict."""
        return _read_cluster_info(self.info_path)

    # ── Public: rebuild registry from disk ────────────────────────────────────

    def rebuild_info(self) -> Dict[str, Any]:
        """
        Walk the Clusters directory tree and rebuild ``cluster_info.json``
        from the JSON files actually present on disk.
        """
        info = _empty_cluster_info()
        for domain_dir in sorted(self.clusters_root.iterdir()):
            if not domain_dir.is_dir() or domain_dir.name.startswith('.'):
                continue
            if domain_dir.name == CLUSTER_INFO_FILENAME:
                continue
            domain_name = domain_dir.name.replace('_', ' ')
            for cat_dir in sorted(domain_dir.iterdir()):
                if not cat_dir.is_dir():
                    continue
                cat_name = cat_dir.name.replace('_', ' ')
                for json_file in sorted(cat_dir.glob("*.json")):
                    _add_document_to_info(info, domain_name, cat_name, json_file.name)

        _write_cluster_info(self.info_path, info)
        print(f"✓ Rebuilt cluster_info.json — {info['total_documents']} documents across "
              f"{len(info['domains'])} domains")
        return info

    # ── Public: main entry point ──────────────────────────────────────────────

    def add_json(self, json_path: Path | str) -> ClusterPlacement:
        """
        Place a SCOPE JSON file into the correct cluster.

        Args:
            json_path: Path to the SCOPE JSON file produced by category_extractor.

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
        info = _read_cluster_info(self.info_path)

        # ── 3. Decide where to place ─────────────────────────────────────────
        if not info["domains"]:
            # First document ever — create directly from its industry metadata
            domain = industry.get("domain", "Uncategorized")
            category = industry.get("category", "General")
            action = "NEW_DOMAIN"
            reasoning = "First document in the system — created initial domain and category."
            print(f"  ℹ No existing clusters — creating first domain: {domain} / {category}")
        else:
            # Use LLM to decide
            decision = self._ask_llm_for_placement(info, industry)
            domain = decision["domain"]
            category = decision["category"]
            action = decision["action"]
            reasoning = decision.get("reasoning", "")
            print(f"  LLM decision: {action} → {domain} / {category}")
            print(f"  Reasoning: {reasoning}")

        # ── 4. Create folder structure & copy file ────────────────────────────
        domain_folder = self.clusters_root / _safe_folder_name(domain)
        category_folder = domain_folder / _safe_folder_name(category)
        category_folder.mkdir(parents=True, exist_ok=True)

        dest_path = category_folder / json_path.name

        # Handle name collisions
        if dest_path.exists():
            stem = json_path.stem
            suffix = json_path.suffix
            counter = 1
            while dest_path.exists():
                dest_path = category_folder / f"{stem}_{counter}{suffix}"
                counter += 1

        shutil.copy2(json_path, dest_path)
        print(f"  ✓ Copied → {dest_path}")

        # ── 5. Update cluster_info.json ───────────────────────────────────────
        info = _add_document_to_info(info, domain, category, dest_path.name)
        _write_cluster_info(self.info_path, info)
        print(f"  ✓ Updated cluster_info.json "
              f"({info['total_documents']} total documents)")

        return ClusterPlacement(
            success=True,
            document_name=document_name,
            json_filename=dest_path.name,
            domain=domain,
            category=category,
            destination_path=str(dest_path),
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
        # Build a compact view of the registry for the prompt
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
            print(f"  ⚠ LLM returned invalid JSON, falling back to document's own labels.")
            decision = {
                "action": "NEW_DOMAIN",
                "domain": industry.get("domain", "Uncategorized"),
                "category": industry.get("category", "General"),
                "reasoning": "LLM response was unparseable; used document labels directly.",
            }

        # Validate required keys
        for key in ("action", "domain", "category"):
            if key not in decision:
                decision.setdefault("action", "NEW_DOMAIN")
                decision.setdefault("domain", industry.get("domain", "Uncategorized"))
                decision.setdefault("category", industry.get("category", "General"))
                decision.setdefault("reasoning", "Missing keys in LLM response; used defaults.")
                break

        # Validate action value
        if decision["action"] not in ("EXISTING", "NEW_CATEGORY", "NEW_DOMAIN"):
            decision["action"] = "NEW_DOMAIN"
            decision["reasoning"] = (
                f"Invalid action '{decision['action']}' — defaulted to NEW_DOMAIN. "
                + decision.get("reasoning", "")
            )

        return decision

    @staticmethod
    def _build_registry_summary(info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Build a compact JSON summary of the registry suitable for the LLM
        prompt.  Includes domain names, category names, and document counts.
        """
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
        """Return a flat list of all documents with their cluster paths."""
        info = self.get_cluster_info()
        docs = []
        for domain in info.get("domains", []):
            for cat in domain.get("categories", []):
                for doc_name in cat.get("documents", []):
                    docs.append({
                        "domain": domain["name"],
                        "category": cat["name"],
                        "filename": doc_name,
                        "path": str(
                            self.clusters_root
                            / _safe_folder_name(domain["name"])
                            / _safe_folder_name(cat["name"])
                            / doc_name
                        ),
                    })
        return docs

    # ── Utility: remove a document ────────────────────────────────────────────

    def remove_document(self, json_filename: str) -> bool:
        """
        Remove a document from its cluster and update the registry.
        Returns True if found and removed.
        """
        info = _read_cluster_info(self.info_path)
        for domain in info.get("domains", []):
            for cat in domain.get("categories", []):
                if json_filename in cat.get("documents", []):
                    # Remove from disk
                    file_path = (
                        self.clusters_root
                        / _safe_folder_name(domain["name"])
                        / _safe_folder_name(cat["name"])
                        / json_filename
                    )
                    if file_path.exists():
                        file_path.unlink()
                        print(f"  ✓ Deleted {file_path}")

                    # Update registry
                    cat["documents"].remove(json_filename)
                    cat["document_count"] = len(cat["documents"])

                    # Remove empty categories
                    if cat["document_count"] == 0:
                        domain["categories"].remove(cat)
                        cat_dir = (
                            self.clusters_root
                            / _safe_folder_name(domain["name"])
                            / _safe_folder_name(cat["name"])
                        )
                        if cat_dir.exists() and not any(cat_dir.iterdir()):
                            cat_dir.rmdir()

                    # Remove empty domains
                    if not domain["categories"]:
                        info["domains"].remove(domain)
                        dom_dir = self.clusters_root / _safe_folder_name(domain["name"])
                        if dom_dir.exists() and not any(dom_dir.iterdir()):
                            dom_dir.rmdir()

                    info["total_documents"] = sum(
                        c["document_count"]
                        for d in info["domains"]
                        for c in d["categories"]
                    )
                    _write_cluster_info(self.info_path, info)
                    return True
        return False


# ── Convenience function ──────────────────────────────────────────────────────

def add_to_cluster(
    json_path: str | Path,
    clusters_root: str | Path = None,
) -> ClusterPlacement:
    """
    One-liner to add a SCOPE JSON to the cluster hierarchy.

    Args:
        json_path:     Path to the scope JSON file.
        clusters_root: Root of the Clusters folder (default: ``./Clusters``).

    Returns:
        ClusterPlacement with all placement details.
    """
    cm = ClusterManager(clusters_root=clusters_root)
    return cm.add_json(json_path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _print_info(info: Dict[str, Any]) -> None:
    """Pretty-print the cluster registry."""
    print(f"\n{'=' * 60}")
    print("CLUSTER REGISTRY")
    print(f"{'=' * 60}")
    print(f"  Total documents : {info.get('total_documents', 0)}")
    print(f"  Last updated    : {info.get('last_updated', 'N/A')}")
    print()

    for domain in info.get("domains", []):
        total_in_domain = sum(c.get("document_count", 0) for c in domain.get("categories", []))
        print(f"  📁 {domain['name']}  ({total_in_domain} documents)")
        for cat in domain.get("categories", []):
            print(f"      📂 {cat['name']}  ({cat.get('document_count', 0)} documents)")
            for doc in cat.get("documents", []):
                print(f"          📄 {doc}")
    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Cluster Manager — place SCOPE JSONs into domain/category clusters"
    )
    sub = parser.add_subparsers(dest="command", help="Sub-command")

    # ── add ───────────────────────────────────────────────────────────────────
    add_p = sub.add_parser("add", help="Add a SCOPE JSON to the cluster hierarchy")
    add_p.add_argument("json_path", type=str, help="Path to the SCOPE JSON file")
    add_p.add_argument("--clusters-dir", type=str, default=None,
                       help="Root of the Clusters folder (default: ./Clusters)")

    # ── info ──────────────────────────────────────────────────────────────────
    info_p = sub.add_parser("info", help="Show the cluster registry")
    info_p.add_argument("--clusters-dir", type=str, default=None,
                        help="Root of the Clusters folder (default: ./Clusters)")

    # ── rebuild ───────────────────────────────────────────────────────────────
    rb_p = sub.add_parser("rebuild", help="Rebuild cluster_info.json from disk")
    rb_p.add_argument("--clusters-dir", type=str, default=None,
                      help="Root of the Clusters folder (default: ./Clusters)")

    # ── remove ────────────────────────────────────────────────────────────────
    rm_p = sub.add_parser("remove", help="Remove a document from its cluster")
    rm_p.add_argument("filename", type=str, help="JSON filename to remove")
    rm_p.add_argument("--clusters-dir", type=str, default=None,
                      help="Root of the Clusters folder (default: ./Clusters)")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    clusters_dir = Path(args.clusters_dir) if getattr(args, "clusters_dir", None) else None
    cm = ClusterManager(clusters_root=clusters_dir)

    if args.command == "add":
        print(f"\n🔄 Adding {args.json_path} to clusters …\n")
        placement = cm.add_json(Path(args.json_path))
        if placement.success:
            print(f"\n✅ Placed in: {placement.domain} / {placement.category}")
            print(f"   Action  : {placement.action}")
            print(f"   File    : {placement.destination_path}")
            if placement.llm_reasoning:
                print(f"   Reason  : {placement.llm_reasoning}")
        else:
            print(f"\n❌ Failed: {placement.error}")
            sys.exit(1)

    elif args.command == "info":
        info = cm.get_cluster_info()
        _print_info(info)

    elif args.command == "rebuild":
        info = cm.rebuild_info()
        _print_info(info)

    elif args.command == "remove":
        ok = cm.remove_document(args.filename)
        if ok:
            print(f"✅ Removed {args.filename}")
        else:
            print(f"❌ {args.filename} not found in any cluster")
            sys.exit(1)
