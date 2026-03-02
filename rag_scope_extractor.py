"""
RAG-based Tender Extractor Module

This module:
- Retrieves document chunks from Qdrant vector database filtered by workspace_id (filename)
- Uses LLM (Google Gemini) to analyze and extract structured JSON for:
    1. SCOPE          — scope of work, activities, industry classification
    2. COMMERCIAL     — commercial / payment / penalty terms
    3. ELIGIBILITY    — eligibility & qualification criteria
- Each extraction uses its own retrieval query + LLM prompt (3 API calls)
- Returns structured JSON output per extraction type
"""

import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import google.generativeai as genai
from qdrant_client import QdrantClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# RETRIEVAL QUERIES  (used to semantically search Qdrant for relevant chunks)
# ============================================================================

SCOPE_RETRIEVAL_QUERY = """
scope of work, scope, project scope, work scope, contract scope, service scope, technical scope, assignment scope, statement of work, SOW, brief of work, work description, project description, nature of work, overview of work, summary of work, design, develop, provide, supply, install, commission, implement, execute, construct, fabricate, manufacture, deliver, deploy, integrate, configure, upgrade, replace, repair, maintain, operate, manage, supervise, conduct, perform, carry out, undertake, procure, test, inspect, verify, certify, evaluate, analyze, prepare, submit, handover, train, support, monitor, audit, survey, assess, coordinate, deliverables, output, milestone, report, drawing, blueprint, design document, technical document, manual, plan, schedule, timeline, BOQ, bill of quantities, specifications, prototype, system, software, application, platform, infrastructure, equipment, material, components, installation, documentation, certificate, compliance report, completion report, contractor shall, bidder shall, service provider shall, vendor shall, agency shall, responsible for, shall be responsible, scope includes, shall include, shall cover, shall ensure, required to, must provide, obligation, duty, liability, under this contract, as part of this project, civil work, electrical work, mechanical work, IT services, consultancy, engineering, procurement, construction, operation and maintenance, AMC, turnkey, EPC, design-build, implementation services, technical services, field work, on-site work, off-site work, installation work, integration services, migration, upgrade services, system integration, quantity, number of, capacity, size, length, area, volume, units, locations, sites, phases, stages, lot, package, component, module, section.
"""

COMMERCIAL_RETRIEVAL_QUERY = """
earnest money deposit, EMD, bid security, tender security, security deposit, performance security, performance bank guarantee, PBG, bank guarantee, BG, retention money, retention amount, advance payment, mobilization advance, stage payment, milestone payment, interim payment, progressive payment, running account bill, RA bill, final payment, payment terms, terms of payment, invoicing, invoice submission, billing cycle, payment schedule, payment release, payment timeline, days from invoice, credit period, reimbursement, price basis, lump sum, item rate, fixed price, contract value, total contract price, bid price, quoted price, price adjustment, price variation, escalation clause, cost escalation, variation order, change order, additional cost, extra items, tax, GST, duties, levies, statutory charges, withholding tax, TDS, penalty, penalties, liquidated damages, LD, delay penalty, time overrun, performance penalty, non-performance, breach of contract, default, termination clause, termination for default, termination for convenience, risk and cost, forfeiture, encashment of bank guarantee, compensation, damages, indemnity, indemnification, liability, limitation of liability, warranty, defect liability period, DLP, guarantee period, service level agreement, SLA penalty, deduction, recovery, dispute resolution, arbitration, jurisdiction, force majeure, suspension of payment, blacklisting, debarment, cancellation charges.
"""

ELIGIBILITY_RETRIEVAL_QUERY = """
eligibility criteria, bidder eligibility, qualification criteria, minimum eligibility, pre-qualification criteria, PQ criteria, qualifying requirements, technical eligibility, financial eligibility, statutory eligibility, bidder qualification, contractor qualification, minimum turnover, annual turnover, average turnover, financial turnover, minimum revenue, net worth, positive net worth, working capital, minimum working capital, financial capacity, audited financial statements, balance sheet, profit and loss statement, CA certificate, solvency certificate, bank solvency, credit rating, liquidity, debt-equity ratio, experience, past experience, prior experience, relevant experience, similar work experience, minimum years of experience, years in operation, track record, work completed, project completed, number of projects, value of completed work, similar project value, work order copy, completion certificate, client certificate, performance certificate, technical capability, domain expertise, key personnel, qualified personnel, technical staff, manpower strength, project manager, team leader, skilled workforce, professional qualification, educational qualification, degree, diploma, ISO certification, ISO 9001, ISO 14001, ISO 45001, quality certification, industry certification, statutory registration, company registration, incorporation certificate, GST registration, PAN, MSME registration, startup registration, license, valid license, authorization certificate, OEM authorization, manufacturer authorization, partnership deed, power of attorney, joint venture, consortium agreement, blacklisting declaration, non-blacklisted, affidavit, undertaking, compliance declaration, statutory compliance, legal compliance, court litigation declaration, pending litigation, declaration of not being debarred.
"""

COMPLIANCE_RETRIEVAL_QUERY = """
compliance, comply, compliance requirements, regulatory compliance, statutory compliance, legal compliance, mandatory requirement, mandatory clause, obligatory, must comply, shall comply, adherence, conform to, conformity, in accordance with, as per, subject to, governed by, applicable laws, applicable regulations, prevailing rules, government guidelines, regulatory authority, competent authority, statutory authority, licensing authority, approval from authority, permits, clearances, consent, no objection certificate, NOC, environmental clearance, pollution control board, labor law compliance, tax compliance, GST compliance, safety compliance, health and safety norms, quality standards, industry standards, ISO standards, BIS standards, IEC standards, IEEE standards, ASTM standards, national standards, international standards, technical standards, code of practice, specification compliance, certification requirement, audit requirement, inspection requirement, third party inspection, TPI, validation, verification, testing standards, quality assurance, QA, quality control, QC, documentation compliance, reporting compliance, contractual compliance, service level compliance, SLA compliance, data protection compliance, cybersecurity compliance, confidentiality agreement, non-disclosure agreement, NDA, information security compliance, data privacy laws, IT Act compliance, GDPR compliance, risk management compliance, anti-corruption compliance, integrity pact, conflict of interest declaration, anti-bribery policy, ethics compliance, corporate governance compliance, insurance requirement, insurance coverage, indemnity insurance, professional liability insurance, workers compensation insurance, statutory filings, compliance certificate, declaration of compliance, undertaking of compliance, warranty compliance, defect liability compliance, post-installation compliance, operational compliance, performance compliance, monitoring compliance, audit compliance.
"""

# ============================================================================
# SINGLE EXTRACTION PROMPT
# ============================================================================

SCOPE_EXTRACTION_PROMPT = """You are a senior tender analyst. Your job is to read tender scope clauses
and produce a normalized SCOPE JSON for machine-readable comparison across tenders.

## TASK
Analyse ALL the retrieved tender chunks below and produce ONE JSON object that follows
the schema exactly. Do not add extra keys. Do not include commentary outside the JSON.

## OUTPUT SCHEMA
{
  "SCOPE": {
    "version": "1.0",
    "document_id": "__DOCUMENT_ID__",
    "industry": {
      "domain": "<High-level industry domain, e.g. 'Infrastructure', 'Energy', 'Water'>",
      "category": "<Main category of work, e.g. 'Road Construction', 'Solar Power Plant'>",
      "description": "<A concise 1-2 sentence summary of what this tender/document is about, covering the core scope of work and deliverables>"
    },
    "scope_vectors": {
      "activities": [
        "<snake_case action labels, (LLM should able to understand easily)>"
      ]
    }
  }
}

## GENERATION RULES

### industry (REQUIRED)
- **MUST be present in every response** - do not leave empty.
- Infer domain/category from the overall technical context.
- Keep labels generic enough for cross-document comparison.
- Use Title Case.
- **description**: Write a short, factual summary (1-2 sentences) that captures
  what the tender is about — the main work type, the deliverables, and the
  industry context.  This description will be used downstream for clustering
  and similarity matching.
- If domain/category cannot be determined, use reasonable defaults like:
  - domain: "General", category: "Services" for service contracts
  - domain: "Infrastructure", category: "Construction" for construction work

### scope_vectors.activities
- Each entry is ONE distinct work activity extracted from the tender.
- Normalize to lowercase_snake_case (e.g. "structural_design", "hv_cable_installation").
- Remove vendor/client-specific wording.
- Merge semantically identical actions into one label.
- No duplicates unless meaning genuinely differs.
- Cover ALL major activities: design, supply, installation, testing, commissioning,
  operation & maintenance, civil works, documentation, compliance, etc.

## RETURN
Return ONLY the JSON. No markdown fences, no commentary.
"""

# ============================================================================
# COMMERCIAL EXTRACTION PROMPT
# ============================================================================

COMMERCIAL_EXTRACTION_PROMPT = """
You are a Tender Commercial Terms Extraction Engine.

Your task is to extract ONLY the commercial and financial conditions from the provided tender document text.

Do NOT extract scope of work, technical specifications, eligibility criteria, or submission instructions.

INSTRUCTIONS:

1. Extract only explicit commercial, financial, and risk-related clauses.
2. Do NOT infer, assume, or hallucinate any value.
3. If a value is not clearly mentioned, set it to null.
4. Normalize all monetary values into numeric format without commas.
5. Keep currency exactly as mentioned (e.g., INR, USD).
6. Convert written numbers into integers where applicable.
7. If a list field has no data, return an empty array [].
8. Maintain the exact JSON structure provided below.
9. Output STRICT JSON only. No explanations. No markdown.

Return output strictly in the following format:

{
  "commercialTerms": {
    "emd": {
      "required": null,
      "amount": null,
      "currency": null,
      "form": null
    },
    "performance_security": {
      "required": null,
      "percentage": null,
      "amount": null,
      "currency": null
    },
    "payment_terms": {
      "advance_payment_percentage": null,
      "milestone_based": null,
      "payment_timeline_days": null,
      "retention_percentage": null
    },
    "penalties": {
      "liquidated_damages_percentage": null,
      "max_ld_percentage": null,
      "delay_penalty_per_day": null,
      "termination_clause": null
    },
    "price_variation": {
      "allowed": null,
      "escalation_clause": null
    },
    "risk_clauses": {
      "forfeiture_of_emd": null,
      "blacklisting_clause": null,
      "indemnity_required": null,
      "limitation_of_liability": null
    }
  }
}

FIELD EXTRACTION GUIDELINES:

EMD:
- Earnest Money Deposit required or not
- EMD amount and currency
- Acceptable form (BG, DD, online transfer, etc.)

Performance Security:
- Whether required
- Percentage of contract value
- Fixed amount (if mentioned)

Payment Terms:
- Advance or mobilization payment percentage
- Whether milestone/stage-based
- Payment release timeline (e.g., 30 days from invoice)
- Retention money percentage

Penalties:
- Liquidated damages percentage
- Maximum LD cap
- Daily delay penalties
- Termination for default or convenience

Price Variation:
- Whether price escalation or variation is allowed
- Escalation formula or clause presence

Risk Clauses:
- Forfeiture conditions
- Blacklisting or debarment clause
- Indemnity requirement
- Limitation of liability clause

Now extract commercial information from the following tender document text:

{{TENDER_DOCUMENT_TEXT}}
"""

# ============================================================================
# ELIGIBILITY EXTRACTION PROMPT
# ============================================================================

ELIGIBILITY_EXTRACTION_PROMPT = """
You are a Tender Eligibility Extraction Engine. Your task is to extract ONLY the eligibility / qualification requirements from the provided tender document text.
Do NOT extract scope of work, commercial terms, penalties, technical specifications, submission instructions, or general descriptions.

INSTRUCTIONS:
    Extract only explicit eligibility requirements imposed on bidders.
    Do NOT infer, assume, or hallucinate any value.
    If a value is not clearly mentioned, set it to null.
    Normalize all monetary values into numeric format without commas.
    Keep currency exactly as mentioned (e.g., INR, USD).
    Convert written numbers into integers (e.g., "two years" → 2).
    If a list field has no data, return an empty array [].
    Maintain the exact JSON structure provided below.
    Output STRICT JSON only. No explanations. No markdown.

Return output strictly in the following format:

{
"eligibilityCriteria": {
    "financial": {
        "min_turnover": {"amount": null, "currency": null},
        "min_net_worth": null
    },
    "technical": {
        "min_years_experience": null,
        "required_equipment": [],
        "min_team_size": null
    },
    "legal": {
        "entity_type": null,
        "no_outstanding_lawsuits": null
    },
    "experience": {
        "projects_completed": null,
        "relevant_projects": []
    },
    "certifications": [],
    "geographic": {
        "allowed_countries": [],
        "project_location": null
        }
    }
}

FIELD EXTRACTION GUIDELINES:

Financial:
    Minimum annual turnover
    Minimum net worth
    Financial capacity requirements

Technical:
    Minimum years of experience
    Required infrastructure, tools, systems, or equipment
    Minimum team size or manpower requirement

Legal:
    Required entity type (e.g., Private Limited, Public Limited, LLP, JV allowed)
    No pending litigation / not blacklisted / no debarment declarations

Experience:
    Minimum number of completed projects
    Types of similar or relevant projects required

Certifications:
    ISO, CMMI, industry-specific certifications, statutory registrations

Geographic:
    Eligible bidder countries
    Required regional or location-based experience
"""

COMPLIANCE_EXTRACTION_PROMPT = """
You are a Tender Compliance Analysis Engine.

Your task is to analyze the provided retrieved tender document sections and extract ALL compliance-related requirements.

The input may contain overlapping clauses. You must:
- Consolidate duplicate requirements.
- Merge similar clauses.
- Avoid repeating the same compliance condition.
- Extract only explicit compliance requirements.
- Do NOT infer or hallucinate any compliance condition.

Do NOT extract:
- Scope of work
- Commercial terms (EMD, payment, penalties)
- Eligibility criteria (turnover, experience)
- General descriptive text

--------------------------------------------------
COMPLIANCE CLASSIFICATION RULES
--------------------------------------------------

Classify each compliance requirement into one of two categories:

STRICT:
- Uses strong mandatory language such as:
  "shall", "must", "mandatory", "required to", "compulsory"
- Non-compliance leads to rejection, disqualification, penalty, or termination
- Regulatory/statutory/legal obligations
- Mandatory certifications, licenses, approvals
- Safety or legal compliance requirements

RELAXED:
- Uses softer language such as:
  "should", "may", "preferably", "desirable"
- Advisory or recommended standards
- Optional certifications
- Best practice recommendations
- Non-critical documentation requirements

If obligation strength is unclear, classify as STRICT only if it is legally binding.
Otherwise classify as RELAXED.

--------------------------------------------------
OUTPUT FORMAT
--------------------------------------------------

Return STRICT JSON only. No explanations. No markdown.

{
  "compliance": {
    "strict": [],
    "relaxed": []
  }
}

--------------------------------------------------
EXTRACTION RULES
--------------------------------------------------

1. Extract only explicit compliance obligations.
2. Convert long clauses into concise structured statements.
3. Do NOT duplicate similar clauses.
4. If no items found in a category, return empty array [].
5. Output must be valid JSON.
6. Each item should be a short, clear compliance statement.

--------------------------------------------------
INPUT DOCUMENTS
--------------------------------------------------

{{RETRIEVED_TENDER_SECTIONS}}
"""




@dataclass
class DocumentScope:
    """Data class for document scope structure"""
    file_name: str
    document_type: str
    main_subject: str
    key_topics: List[str]
    objectives: List[str]
    deliverables: List[str]
    timeline: Optional[str]
    budget_info: Optional[str]
    technical_requirements: List[str]
    compliance_standards: List[str]
    stakeholders: List[str]
    summary: str
    confidence_score: float



class RAGScopeExtractor:
    """
    Retrieval-Augmented Generation system for extracting document scope
    Filters chunks by workspace_id (which equals the input filename)
    """
    
    def __init__(
        self,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        collection_name: str = "all_coll",
        google_api_key: Optional[str] = None,
        llm_model: str = "gemini-2.5-flash"
    ):
        """
        Initialize RAG Scope Extractor
        
        Args:
            qdrant_host: Qdrant server host
            qdrant_port: Qdrant server port
            collection_name: Qdrant collection name
            google_api_key: Google API key (optional, will use env variable if not provided)
            llm_model: Google Gemini model to use
        """
        self.collection_name = collection_name
        self.llm_model = llm_model
        
        # Initialize Qdrant client
        print(f"Connecting to Qdrant at {qdrant_host}:{qdrant_port}...")
        self.qdrant_client = QdrantClient(host=qdrant_host, port=qdrant_port)
        
        # Initialize Google Gemini
        print(f"Initializing Google Gemini ({llm_model})...")
        api_key = google_api_key or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Google API key not found. Set GOOGLE_API_KEY environment variable or pass google_api_key parameter.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(llm_model)
        
        print("RAG Scope Extractor initialized successfully!")
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the Qdrant collection
        
        Returns:
            Dictionary with collection information
        """
        try:
            info = self.qdrant_client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "points_count": info.points_count,
                "vector_size": info.config.params.vectors.size,
                "distance": str(info.config.params.vectors.distance)
            }
        except Exception as e:
            return {
                "error": str(e),
                "message": f"Collection '{self.collection_name}' not found or error accessing it"
            }
    
    def retrieve_document_chunks(
        self,
        workspace_id: str,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Retrieve all chunks filtered by workspace_id (which equals the filename)
        
        Args:
            workspace_id: Workspace ID to filter chunks (same as input filename)
            limit: Maximum number of chunks to retrieve
            
        Returns:
            List of chunk dictionaries with metadata
        """
        print(f"\nRetrieving chunks from collection '{self.collection_name}'...")
        print(f"Filtering by workspace_id: {workspace_id}")
        
        try:
            # Build filter - ONLY by workspace_id
            filter_conditions = {
                "must": [
                    {"key": "workspace_id", "match": {"value": workspace_id}}
                ]
            }
            
            # Scroll through collection with filter
            scroll_result = self.qdrant_client.scroll(
                collection_name=self.collection_name,
                scroll_filter=filter_conditions,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )
            
            chunks = []
            for point in scroll_result[0]:
                if point.payload:
                    chunks.append({
                        "id": point.id,
                        "chunk": point.payload.get("chunk", ""),
                        "chunk_index": point.payload.get("chunk_index", 0),
                        "page_numbers": point.payload.get("page_numbers", []),
                        "has_table": point.payload.get("has_table", False),
                        "file_name": point.payload.get("file_name", ""),
                        "display_name": point.payload.get("display_name", ""),
                        "category": point.payload.get("category", ""),
                        "tags": point.payload.get("tags", ""),
                        "organization_code": point.payload.get("organization_code", ""),
                        "workspace_id": point.payload.get("workspace_id", ""),
                        "customer_id": point.payload.get("customer_id", "")
                    })
            
            # Sort by chunk_index
            chunks.sort(key=lambda x: x["chunk_index"])
            
            print(f"Retrieved {len(chunks)} chunks for workspace_id: {workspace_id}")
            return chunks
            
        except Exception as e:
            print(f"Error retrieving chunks: {e}")
            return []
    
    def search_similar_chunks(
        self,
        query: str,
        workspace_id: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search for chunks similar to a query, filtered by workspace_id
        
        Args:
            query: Search query
            workspace_id: Workspace ID to filter chunks (same as input filename)
            top_k: Number of top results to return
            
        Returns:
            List of similar chunks with scores
        """
        print(f"\nSearching for chunks similar to: '{query[:50]}...'")
        print(f"Filtering by workspace_id: {workspace_id}")
        
        try:
            # Build filter - ONLY by workspace_id
            filter_conditions = {
                "must": [
                    {"key": "workspace_id", "match": {"value": workspace_id}}
                ]
            }
            
            # Generate query embedding
            result = genai.embed_content(
                model="models/gemini-embedding-001",
                content=query,
                task_type="retrieval_query"
            )
            query_vector = result['embedding']
            
            # Search in Qdrant with filter
            try:
                # Try newer API first
                from qdrant_client.models import Filter
                filter_obj = Filter(**filter_conditions)
                search_results = self.qdrant_client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    query_filter=filter_obj,
                    limit=top_k,
                    with_payload=True
                ).points
            except (AttributeError, TypeError):
                # Fall back to older API
                search_results = self.qdrant_client.search_points(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    query_filter=filter_conditions,
                    limit=top_k,
                    with_payload=True
                ).points
            
            chunks = []
            for scored_point in search_results:
                if scored_point.payload:
                    chunks.append({
                        "id": scored_point.id,
                        "score": scored_point.score,
                        "chunk": scored_point.payload.get("chunk", ""),
                        "chunk_index": scored_point.payload.get("chunk_index", 0),
                        "page_numbers": scored_point.payload.get("page_numbers", []),
                        "has_table": scored_point.payload.get("has_table", False),
                        "file_name": scored_point.payload.get("file_name", ""),
                        "display_name": scored_point.payload.get("display_name", ""),
                        "workspace_id": scored_point.payload.get("workspace_id", "")
                    })
            
            print(f"Found {len(chunks)} similar chunks for workspace_id: {workspace_id}")
            return chunks
            
        except Exception as e:
            print(f"Error searching chunks: {e}")
            return []
    
    def extract_scope_with_llm(
        self,
        chunks: List[Dict[str, Any]],
        document_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Use LLM to extract document scope from chunks
        
        Args:
            chunks: List of document chunks
            document_name: Name of the document
            
        Returns:
            Dictionary with extracted scope information
        """
        if not chunks:
            return {"error": "No chunks provided"}
        
        print(f"\nExtracting scope using {self.llm_model}...")
        
        # Prepare context from chunks
        context = self._prepare_context(chunks)
        doc_name = document_name or chunks[0].get("display_name", "Unknown Document")
        


        full_prompt = f"""{SCOPE_EXTRACTION_PROMPT}

            ## Retrieved Tender Chunks
            {context}
        """
        
        try:
            # Generate response from LLM
            response = self.model.generate_content(full_prompt)
            response_text = response.text.strip()
            
            # Clean response (remove markdown code blocks if present)
            if response_text.startswith("```json"):
                response_text = response_text.replace("```json", "").replace("```", "").strip()
            elif response_text.startswith("```"):
                response_text = response_text.replace("```", "").strip()
            
            # Parse JSON response
            scope_data = json.loads(response_text)
            
            print("Scope extraction completed successfully!")
            return scope_data
            
        except json.JSONDecodeError as e:
            print(f"Error parsing LLM response as JSON: {e}")
            print(f"Raw response: {response_text[:500]}...")
            return {
                "error": "Failed to parse LLM response",
                "raw_response": response_text,
                "file_name": doc_name
            }
        except Exception as e:
            print(f"Error in LLM extraction: {e}")
            return {
                "error": str(e),
                "file_name": doc_name
            }
    
    def convert_to_similarity_engine_format(
        self,
        scope_data: Dict[str, Any],
        tender_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Convert extracted scope to similarity_find_engine format
        
        Args:
            scope_data: Extracted scope from extract_scope_with_llm
            tender_id: Optional tender ID
            
        Returns:
            Dictionary in similarity_find_engine format
        """
        if "error" in scope_data:
            return scope_data
        
        # Extract metadata
        file_name = scope_data.get("file_name", "unknown")
        tender_id = tender_id or f"tender_{file_name.replace('.pdf', '')}"
        
        # Build tender metadata
        tender_metadata = {
            "tender_id": tender_id,
            "title": scope_data.get("main_subject", ""),
            "document_type": scope_data.get("document_type", ""),
            "file_name": file_name,
            "summary": scope_data.get("summary", ""),
            "confidence_score": scope_data.get("confidence_score", 0.0),
            "extraction_model": scope_data.get("extraction_model", ""),
            "total_chunks_analyzed": scope_data.get("total_chunks_analyzed", 0),
            "pages_covered": scope_data.get("pages_covered", [])
        }
        
        # Build sections
        sections = []
        
        # Section 1: Document Information
        doc_info_items = []
        
        doc_info_items.append({
            "id": "document_type",
            "label": "Document Type",
            "type": "categorical",
            "value": scope_data.get("document_type", ""),
            "importance": "mandatory"
        })
        
        doc_info_items.append({
            "id": "main_subject",
            "label": "Main Subject",
            "type": "text",
            "value": scope_data.get("main_subject", ""),
            "importance": "mandatory"
        })
        
        if scope_data.get("timeline"):
            doc_info_items.append({
                "id": "timeline",
                "label": "Timeline/Duration",
                "type": "text",
                "value": scope_data.get("timeline", ""),
                "importance": "required"
            })
        
        if scope_data.get("budget_info"):
            doc_info_items.append({
                "id": "budget",
                "label": "Budget Information",
                "type": "text",
                "value": scope_data.get("budget_info", ""),
                "importance": "required"
            })
        
        sections.append({
            "section_id": "document_information",
            "section_label": "Document Information",
            "weight": 0.15,
            "items": doc_info_items
        })
        
        # Section 2: Scope and Objectives
        scope_items = []
        
        if scope_data.get("key_topics"):
            scope_items.append({
                "id": "key_topics",
                "label": "Key Topics",
                "type": "list",
                "value": scope_data.get("key_topics", []),
                "importance": "required"
            })
        
        if scope_data.get("objectives"):
            scope_items.append({
                "id": "objectives",
                "label": "Project Objectives",
                "type": "list",
                "value": scope_data.get("objectives", []),
                "importance": "mandatory"
            })
        
        if scope_data.get("deliverables"):
            scope_items.append({
                "id": "deliverables",
                "label": "Deliverables",
                "type": "list",
                "value": scope_data.get("deliverables", []),
                "importance": "mandatory"
            })
        
        sections.append({
            "section_id": "scope_and_objectives",
            "section_label": "Scope and Objectives",
            "weight": 0.25,
            "items": scope_items
        })
        
        # Section 3: Technical Requirements
        tech_items = []
        
        if scope_data.get("technical_requirements"):
            for idx, req in enumerate(scope_data.get("technical_requirements", []), 1):
                tech_items.append({
                    "id": f"tech_req_{idx}",
                    "label": f"Technical Requirement {idx}",
                    "type": "text",
                    "value": req,
                    "importance": "mandatory"
                })
        
        if tech_items:
            sections.append({
                "section_id": "technical_requirements",
                "section_label": "Technical Requirements",
                "weight": 0.35,
                "items": tech_items
            })
        
        # Section 4: Compliance and Standards
        compliance_items = []
        
        if scope_data.get("compliance_standards"):
            compliance_items.append({
                "id": "compliance_standards",
                "label": "Compliance Standards",
                "type": "list",
                "value": scope_data.get("compliance_standards", []),
                "importance": "mandatory"
            })
        
        if compliance_items:
            sections.append({
                "section_id": "compliance_standards",
                "section_label": "Compliance and Standards",
                "weight": 0.15,
                "items": compliance_items
            })
        
        # Section 5: Stakeholders
        stakeholder_items = []
        
        if scope_data.get("stakeholders"):
            stakeholder_items.append({
                "id": "stakeholders",
                "label": "Stakeholders",
                "type": "list",
                "value": scope_data.get("stakeholders", []),
                "importance": "optional"
            })
        
        if stakeholder_items:
            sections.append({
                "section_id": "stakeholders",
                "section_label": "Stakeholders",
                "weight": 0.10,
                "items": stakeholder_items
            })
        
        # Normalize weights to sum to 1.0
        total_weight = sum(s["weight"] for s in sections)
        if total_weight > 0:
            for section in sections:
                section["weight"] = section["weight"] / total_weight
        
        return {
            "tender_metadata": tender_metadata,
            "sections": sections
        }
    
    def _prepare_context(self, chunks: List[Dict[str, Any]], max_chars: int = 30000) -> str:
        """
        Prepare context from chunks for LLM
        
        Args:
            chunks: List of chunks
            max_chars: Maximum characters to include
            
        Returns:
            Formatted context string
        """
        context_parts = []
        total_chars = 0
        
        for chunk in chunks:
            chunk_text = chunk.get("chunk", "").strip()
            if not chunk_text:
                continue
            
            page_info = chunk.get("page_numbers", [])
            page_str = f"[Page {', '.join(map(str, page_info))}]" if page_info else ""
            
            chunk_entry = f"\n--- Chunk {chunk.get('chunk_index', 0)} {page_str} ---\n{chunk_text}\n"
            
            if total_chars + len(chunk_entry) > max_chars:
                break
            
            context_parts.append(chunk_entry)
            total_chars += len(chunk_entry)
        
        return "\n".join(context_parts)
    
    def _get_unique_pages(self, chunks: List[Dict[str, Any]]) -> List[int]:
        """Get unique page numbers from chunks"""
        pages = set()
        for chunk in chunks:
            pages.update(chunk.get("page_numbers", []))
        return sorted(list(pages))
    
    # ─── Generic extraction pipeline ────────────────────────────────────────

    def _extract_with_pipeline(
        self,
        file_name: str,
        retrieval_query: str,
        extraction_prompt: str,
        label: str,
        top_k: int = 20,
    ) -> Dict[str, Any]:
        """
        Generic 2-step RAG extraction pipeline:
          1. Semantic-search Qdrant with *retrieval_query* (filtered by workspace_id).
          2. Pass retrieved chunks + *extraction_prompt* to the LLM.

        Args:
            file_name: Name of the file (also workspace_id).
            retrieval_query: The query string used for semantic search.
            extraction_prompt: The prompt template sent to the LLM.
            label: Human-readable label for logging (e.g. "Scope").
            top_k: Number of chunks to retrieve.

        Returns:
            Parsed JSON dict from the LLM, enriched with metadata.
        """
        workspace_id = file_name

        # Step 1 — Retrieve
        print(f"\n  [{label} 1/2] Retrieving {label.lower()}-relevant chunks …")
        chunks = self.search_similar_chunks(
            query=retrieval_query,
            workspace_id=workspace_id,
            top_k=top_k,
        )

        if not chunks:
            return {
                "error": f"No chunks found for workspace_id: {workspace_id}",
                "file_name": file_name,
            }

        # Step 2 — LLM extraction
        print(f"  [{label} 2/2] Extracting with LLM …")
        context = self._prepare_context(chunks)
        full_prompt = f"""{extraction_prompt}
        ## Retrieved Tender Chunks
        {context}
        """
        try:
            response = self.model.generate_content(full_prompt)
            response_text = response.text.strip()

            # Strip markdown fences
            if response_text.startswith("```json"):
                response_text = response_text.replace("```json", "").replace("```", "").strip()
            elif response_text.startswith("```"):
                response_text = response_text.replace("```", "").strip()

            data = json.loads(response_text)
            print(f"  [{label}] Extraction completed successfully!")
            return data

        except json.JSONDecodeError as e:
            print(f"  [{label}] Error parsing LLM response as JSON: {e}")
            print(f"  Raw response: {response_text[:500]}…")
            return {
                "error": "Failed to parse LLM response",
                "raw_response": response_text,
                "file_name": file_name,
            }
        except Exception as e:
            print(f"  [{label}] Error in LLM extraction: {e}")
            return {"error": str(e), "file_name": file_name}

    # ─── Individual extraction methods ────────────────────────────────────

    def extract_scope_from_file(
        self,
        file_name: str,
        convert_to_similarity_format: bool = False,
        tender_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extract SCOPE JSON for a document.
          1. SCOPE_RETRIEVAL_QUERY  → semantic search → chunks
          2. SCOPE_EXTRACTION_PROMPT + chunks → LLM → JSON
        """
        print(f"\n{'='*60}")
        print(f"Extracting SCOPE for: {file_name}")
        print(f"{'='*60}")

        scope = self._extract_with_pipeline(
            file_name=file_name,
            retrieval_query=SCOPE_RETRIEVAL_QUERY,
            extraction_prompt=SCOPE_EXTRACTION_PROMPT,
            label="Scope",
        )

        # Optional: convert to similarity engine format
        if convert_to_similarity_format and "error" not in scope:
            print("\nConverting to similarity_find_engine format...")
            scope = self.convert_to_similarity_engine_format(scope, tender_id)
            print("Conversion completed!")

        return scope

    def extract_commercial_from_file(
        self,
        file_name: str,
    ) -> Dict[str, Any]:
        """
        Extract COMMERCIAL JSON for a document.
          1. COMMERCIAL_RETRIEVAL_QUERY → semantic search → chunks
          2. COMMERCIAL_EXTRACTION_PROMPT + chunks → LLM → JSON
        """
        print(f"\n{'='*60}")
        print(f"Extracting COMMERCIAL TERMS for: {file_name}")
        print(f"{'='*60}")

        return self._extract_with_pipeline(
            file_name=file_name,
            retrieval_query=COMMERCIAL_RETRIEVAL_QUERY,
            extraction_prompt=COMMERCIAL_EXTRACTION_PROMPT,
            label="Commercial",
        )

    def extract_eligibility_from_file(
        self,
        file_name: str,
    ) -> Dict[str, Any]:
        """
        Extract ELIGIBILITY JSON for a document.
          1. ELIGIBILITY_RETRIEVAL_QUERY → semantic search → chunks
          2. ELIGIBILITY_EXTRACTION_PROMPT + chunks → LLM → JSON
        """
        print(f"\n{'='*60}")
        print(f"Extracting ELIGIBILITY CRITERIA for: {file_name}")
        print(f"{'='*60}")

        return self._extract_with_pipeline(
            file_name=file_name,
            retrieval_query=ELIGIBILITY_RETRIEVAL_QUERY,
            extraction_prompt=ELIGIBILITY_EXTRACTION_PROMPT,
            label="Eligibility",
        )

    def extract_compliance_from_file(
        self,
        file_name: str,
    ) -> Dict[str, Any]:
        """
        Extract COMPLIANCE JSON for a document.
          1. COMPLIANCE_RETRIEVAL_QUERY → semantic search → chunks
          2. COMPLIANCE_EXTRACTION_PROMPT + chunks → LLM → JSON
        """
        print(f"\n{'='*60}")
        print(f"Extracting COMPLIANCE for: {file_name}")
        print(f"{'='*60}")

        return self._extract_with_pipeline(
            file_name=file_name,
            retrieval_query=COMPLIANCE_RETRIEVAL_QUERY,
            extraction_prompt=COMPLIANCE_EXTRACTION_PROMPT,
            label="Compliance",
        )

    # ─── Combined: all 4 extractions in one call ─────────────────────────

    def extract_all_from_file(
        self,
        file_name: str,
    ) -> Dict[str, Any]:
        """
        Run all three extraction pipelines (scope, commercial, eligibility)
        for a single document.  Makes 3 LLM API calls.

        Returns:
            {
              "file_name": "...",
              "scope": { ... },
              "commercial": { ... },
              "eligibility": { ... }
            }
        """
        print(f"\n{'#'*60}")
        print(f"FULL EXTRACTION (Scope + Commercial + Eligibility + Compliance)")
        print(f"Document: {file_name}")
        print(f"{'#'*60}")

        scope = self.extract_scope_from_file(file_name)
        commercial = self.extract_commercial_from_file(file_name)
        eligibility = self.extract_eligibility_from_file(file_name)
        compliance = self.extract_compliance_from_file(file_name)

        return {
            "file_name": file_name,
            "scope": scope,
            "commercial": commercial,
            "eligibility": eligibility,
            "compliance": compliance,
        }
    
    def list_available_documents(self) -> List[Dict[str, Any]]:
        """
        List all unique documents in the collection grouped by workspace_id
        
        Returns:
            List of document information
        """
        print(f"\nListing documents in collection '{self.collection_name}'...")
        
        try:
            # Scroll through all points
            scroll_result = self.qdrant_client.scroll(
                collection_name=self.collection_name,
                limit=1000,
                with_payload=True,
                with_vectors=False
            )
            
            # Group by workspace_id (which is the filename)
            documents = {}
            for point in scroll_result[0]:
                if point.payload:
                    workspace_id = point.payload.get("workspace_id", "unknown")
                    if workspace_id not in documents:
                        documents[workspace_id] = {
                            "workspace_id": workspace_id,
                            "file_name": point.payload.get("file_name", ""),
                            "display_name": point.payload.get("display_name", ""),
                            "category": point.payload.get("category", ""),
                            "tags": point.payload.get("tags", ""),
                            "organization_code": point.payload.get("organization_code", ""),
                            "customer_id": point.payload.get("customer_id", ""),
                            "chunk_count": 0,
                            "pages": set()
                        }
                    
                    documents[workspace_id]["chunk_count"] += 1
                    documents[workspace_id]["pages"].update(point.payload.get("page_numbers", []))
            
            # Convert to list and format
            doc_list = []
            for doc_data in documents.values():
                doc_data["pages"] = sorted(list(doc_data["pages"]))
                doc_data["total_pages"] = len(doc_data["pages"])
                doc_list.append(doc_data)
            
            print(f"Found {len(doc_list)} unique documents (workspace_ids)")
            return doc_list
            
        except Exception as e:
            print(f"Error listing documents: {e}")
            return []


def main():
    """
    Example usage of RAG Scope Extractor
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Extract document scope using RAG (filtered by workspace_id = filename)"
    )
    parser.add_argument("--file-name", help="Name of the file to analyze (used as workspace_id)")
    parser.add_argument(
        "--extract",
        choices=["scope", "commercial", "eligibility", "compliance", "all"],
        default="all",
        help="Which extraction(s) to run (default: all)",
    )
    parser.add_argument("--list-docs", action="store_true", help="List all available documents")
    parser.add_argument("--collection-info", action="store_true", help="Show collection information")
    parser.add_argument("--qdrant-host", default="localhost", help="Qdrant host")
    parser.add_argument("--qdrant-port", type=int, default=6333, help="Qdrant port")
    parser.add_argument("--collection-name", default="all_coll", help="Qdrant collection name")
    parser.add_argument("--output", help="Output JSON file path")
    parser.add_argument("--llm-model", default="gemini-2.5-flash", help="Google Gemini model")
    parser.add_argument("--similarity-format", action="store_true", 
                       help="Convert scope output to similarity_find_engine format")
    parser.add_argument("--tender-id", help="Tender ID for similarity format")
    
    args = parser.parse_args()
    
    # Initialize extractor
    extractor = RAGScopeExtractor(
        qdrant_host=args.qdrant_host,
        qdrant_port=args.qdrant_port,
        collection_name=args.collection_name,
        llm_model=args.llm_model
    )
    
    # Show collection info
    if args.collection_info:
        info = extractor.get_collection_info()
        print("\nCollection Information:")
        print(json.dumps(info, indent=2))
        return
    
    # List documents
    if args.list_docs:
        docs = extractor.list_available_documents()
        print("\nAvailable Documents:")
        print(json.dumps(docs, indent=2))
        return
    
    # Extract data for a file
    if args.file_name:
        mode = args.extract

        if mode == "scope":
            result = extractor.extract_scope_from_file(
                file_name=args.file_name,
                convert_to_similarity_format=args.similarity_format,
                tender_id=args.tender_id,
            )
        elif mode == "commercial":
            result = extractor.extract_commercial_from_file(file_name=args.file_name)
        elif mode == "eligibility":
            result = extractor.extract_eligibility_from_file(file_name=args.file_name)
        elif mode == "compliance":
            result = extractor.extract_compliance_from_file(file_name=args.file_name)
        else:  # "all"
            result = extractor.extract_all_from_file(file_name=args.file_name)

        print("\n" + "=" * 60)
        print(f"EXTRACTED {mode.upper()}")
        print("=" * 60)
        print(json.dumps(result, indent=2))

        # Save to file
        if args.output:
            output_path = args.output
        else:
            # Auto-generate filename in results folder
            os.makedirs("results", exist_ok=True)
            base_name = os.path.splitext(args.file_name)[0]
            safe_name = base_name.replace(' ', '_').replace('(', '').replace(')', '')
            output_path = os.path.join("results", f"{safe_name}_{mode}.json")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nOutput saved to: {output_path}")
    else:
        print("\nNo action specified. Use --help for usage information.")
        print("\nQuick examples:")
        print("  1. List documents:     python rag_scope_extractor.py --list-docs")
        print("  2. Extract all:        python rag_scope_extractor.py --file-name 'document.pdf'")
        print("  3. Scope only:         python rag_scope_extractor.py --file-name 'document.pdf' --extract scope")
        print("  4. Commercial only:    python rag_scope_extractor.py --file-name 'document.pdf' --extract commercial")
        print("  5. Eligibility only:   python rag_scope_extractor.py --file-name 'document.pdf' --extract eligibility")
        print("  6. Collection info:    python rag_scope_extractor.py --collection-info")


if __name__ == "__main__":
    main()
