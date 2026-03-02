"""
PDF Chunking and Qdrant Storage Module

This module handles:
- PDF parsing using PyMuPDF
- Text extraction and chunking
- Table detection
- Payload creation and storage in Qdrant vector database
"""

import fitz  # PyMuPDF
import os
import json
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import uuid
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class ChunkPayload:
    """Data class for chunk payload structure"""
    chunk: str
    organization_code: str
    workspace_id: str
    customer_id: str
    display_name: str
    file_name: str
    file_id: str
    parent_file_id: str
    category: str
    tags: str
    chunk_index: int
    page_numbers: List[int]
    has_table: bool
    version_number: str
    is_latest_version: bool


class PDFChunker:
    """
    Handles PDF processing, chunking, and payload creation
    """
    
    def __init__(
        self,
        chunk_size: int = 2500,
        chunk_overlap: int = 800,
        organization_code: str = "pm",
        workspace_id: str = "",
        customer_id: str = "77",
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        collection_name: str = "all_coll",
        embedding_model: str = "google",
        google_api_key: Optional[str] = None
    ):
        """
        Initialize PDFChunker
        
        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Number of overlapping characters between chunks
            organization_code: Organization identifier
            workspace_id: Workspace identifier
            customer_id: Customer identifier
            qdrant_host: Qdrant server host
            qdrant_port: Qdrant server port
            collection_name: Qdrant collection name
            embedding_model: "google" for Google embeddings or SentenceTransformer model name
            google_api_key: Google API key (optional, will use env variable if not provided)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.organization_code = organization_code
        self.workspace_id = workspace_id
        self.customer_id = customer_id
        self.collection_name = collection_name
        self.embedding_type = embedding_model
        
        # Initialize Qdrant client
        self.qdrant_client = QdrantClient(host=qdrant_host, port=qdrant_port)
        
        # Initialize embedding model
        if embedding_model == "google":
            print("Using Google embeddings (gemini-embedding-001)...")
            api_key = google_api_key or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Google API key not found. Set GOOGLE_API_KEY environment variable or pass google_api_key parameter.")
            genai.configure(api_key=api_key)
            self.embedding_model = "models/gemini-embedding-001"
            self.vector_size = 3072  # gemini-embedding-001 produces 3072-dimensional vectors
            print(f"Google embeddings configured. Vector size: {self.vector_size}")
        else:
            print(f"Loading SentenceTransformer model: {embedding_model}...")
            self.embedding_model = SentenceTransformer(embedding_model)
            self.vector_size = self.embedding_model.get_sentence_embedding_dimension()
            print(f"Embedding model loaded. Vector size: {self.vector_size}")
        
        # Ensure collection exists
        self._ensure_collection_exists()
    
    def _ensure_collection_exists(self):
        """
        Ensure the Qdrant collection exists, create if it doesn't
        """
        try:
            collections = self.qdrant_client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.collection_name not in collection_names:
                print(f"Creating collection: {self.collection_name}")
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                print(f"Collection '{self.collection_name}' created successfully")
            else:
                print(f"Collection '{self.collection_name}' already exists")
        except Exception as e:
            print(f"Error ensuring collection exists: {e}")
            raise
    
    def parse_pdf(self, pdf_path: str) -> Dict[int, Dict[str, Any]]:
        """
        Parse PDF and extract text and metadata per page
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary with page numbers as keys and page data as values
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        doc = fitz.open(pdf_path)
        pages_data = {}
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract text
            text = page.get_text("text")
            
            # Check for tables (simplified detection based on text structure)
            has_table = self._detect_table(page)
            
            pages_data[page_num + 1] = {
                "text": text,
                "has_table": has_table,
                "page_number": page_num + 1
            }
        
        doc.close()
        return pages_data
    
    def _detect_table(self, page: fitz.Page) -> bool:
        """
        Detect if a page contains tables
        
        Args:
            page: PyMuPDF page object
            
        Returns:
            True if table detected, False otherwise
        """
        # Check for table structures using multiple methods
        text = page.get_text("text")
        
        # Method 1: Check for pipe characters (common in tables)
        pipe_count = text.count('|')
        if pipe_count > 10:  # Threshold for table detection
            return True
        
        # Method 2: Check for tab characters or multiple spaces (column alignment)
        lines = text.split('\n')
        aligned_lines = sum(1 for line in lines if '\t' in line or '  ' in line)
        if aligned_lines > 5:
            return True
        
        # Method 3: Check for explicit table structures in PDF
        try:
            tables = page.find_tables()
            if tables and len(tables.tables) > 0:
                return True
        except:
            pass  # Some PyMuPDF versions may not have this feature
        
        return False
    
    def create_chunks(
        self,
        pages_data: Dict[int, Dict[str, Any]],
        preserve_page_boundaries: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Create text chunks from parsed pages
        
        Args:
            pages_data: Dictionary of page data from parse_pdf
            preserve_page_boundaries: If True, chunks won't span across pages
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        chunks = []
        
        if preserve_page_boundaries:
            # Chunk each page separately
            for page_num, page_data in pages_data.items():
                page_chunks = self._chunk_text(
                    page_data["text"],
                    page_num,
                    page_data["has_table"]
                )
                chunks.extend(page_chunks)
        else:
            # Combine all text and chunk across pages
            all_text = ""
            page_mapping = []
            
            for page_num in sorted(pages_data.keys()):
                page_text = pages_data[page_num]["text"]
                start_pos = len(all_text)
                all_text += page_text + "\n"
                end_pos = len(all_text)
                page_mapping.append({
                    "page_num": page_num,
                    "start": start_pos,
                    "end": end_pos,
                    "has_table": pages_data[page_num]["has_table"]
                })
            
            chunks = self._chunk_text_with_page_mapping(all_text, page_mapping)
        
        return chunks
    
    def _chunk_text(
        self,
        text: str,
        page_num: int,
        has_table: bool
    ) -> List[Dict[str, Any]]:
        """
        Split text into chunks for a single page
        
        Args:
            text: Text to chunk
            page_num: Page number
            has_table: Whether page has table
            
        Returns:
            List of chunk dictionaries
        """
        chunks = []
        start = 0
        chunk_idx = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence or word boundary
            if end < len(text):
                # Look for sentence boundary
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + self.chunk_size // 2:
                    end = sentence_end + 1
                else:
                    # Look for word boundary
                    space_pos = text.rfind(' ', start, end)
                    if space_pos > start:
                        end = space_pos
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page_numbers": [page_num],
                    "has_table": has_table,
                    "chunk_index": chunk_idx
                })
                chunk_idx += 1
            
            # Move start position with overlap
            start = end - self.chunk_overlap if end < len(text) else end
        
        return chunks
    
    def _chunk_text_with_page_mapping(
        self,
        text: str,
        page_mapping: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Split text into chunks with page number tracking
        
        Args:
            text: Combined text from all pages
            page_mapping: List of page position mappings
            
        Returns:
            List of chunk dictionaries
        """
        chunks = []
        start = 0
        chunk_idx = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence or word boundary
            if end < len(text):
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + self.chunk_size // 2:
                    end = sentence_end + 1
                else:
                    space_pos = text.rfind(' ', start, end)
                    if space_pos > start:
                        end = space_pos
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                # Determine which pages this chunk spans
                page_numbers = []
                has_table = False
                
                for page_info in page_mapping:
                    # Check if chunk overlaps with this page
                    if not (end <= page_info["start"] or start >= page_info["end"]):
                        page_numbers.append(page_info["page_num"])
                        if page_info["has_table"]:
                            has_table = True
                
                chunks.append({
                    "text": chunk_text,
                    "page_numbers": page_numbers if page_numbers else [1],
                    "has_table": has_table,
                    "chunk_index": chunk_idx
                })
                chunk_idx += 1
            
            start = end - self.chunk_overlap if end < len(text) else end
        
        return chunks
    
    def create_payloads(
        self,
        pdf_path: str,
        chunks: List[Dict[str, Any]],
        category: str = "document",
        tags: str = "pdf",
        parent_file_id: str = "",
        version_number: str = "1",
        is_latest_version: bool = True
    ) -> List[ChunkPayload]:
        """
        Create Quadrant payloads from chunks
        
        Args:
            pdf_path: Path to the PDF file
            chunks: List of chunk dictionaries
            category: Document category
            tags: Document tags
            parent_file_id: Parent file identifier
            version_number: Version number
            is_latest_version: Whether this is the latest version
            
        Returns:
            List of ChunkPayload objects
        """
        base_name = os.path.basename(pdf_path)
        display_name = base_name
        file_name = base_name.replace(' ', '_').replace('.pdf', '.pdf')
        file_id = file_name
        
        payloads = []
        
        for chunk_data in chunks:
            payload = ChunkPayload(
                chunk=chunk_data["text"],
                organization_code=self.organization_code,
                workspace_id=display_name,
                customer_id=display_name,
                display_name=display_name,
                file_name=file_name,
                file_id=file_id,
                parent_file_id=parent_file_id,
                category=category,
                tags=tags,
                chunk_index=chunk_data["chunk_index"] + 1,  # 1-indexed
                page_numbers=chunk_data["page_numbers"],
                has_table=chunk_data["has_table"],
                version_number=version_number,
                is_latest_version=is_latest_version
            )
            payloads.append(payload)
        
        return payloads
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text using configured model
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as list of floats
        """
        if self.embedding_type == "google":
            result = genai.embed_content(
                model="models/gemini-embedding-001",
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
        else:
            return self.embedding_model.encode(text).tolist()
    
    def store_in_qdrant(self, payload: ChunkPayload) -> Dict[str, Any]:
        """
        Store a single payload in Qdrant
        
        Args:
            payload: ChunkPayload object
            
        Returns:
            Result dictionary with success status
        """
        try:
            # Generate embedding for the chunk
            embedding = self._generate_embedding(payload.chunk)
            
            # Create a unique ID for this point
            point_id = str(uuid.uuid4())
            
            # Convert payload to dict for storage
            payload_dict = asdict(payload)
            
            # Create point
            point = PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload_dict
            )
            
            # Upsert to Qdrant
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            
            return {
                "success": True,
                "point_id": point_id,
                "chunk_index": payload.chunk_index
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "chunk_index": payload.chunk_index
            }
    
    def process_pdf(
        self,
        pdf_path: str,
        store_in_qdrant: bool = True,
        save_payloads: bool = True,
        output_dir: str = "output",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Complete PDF processing pipeline
        
        Args:
            pdf_path: Path to the PDF file
            store_in_qdrant: Whether to store payloads in Qdrant
            save_payloads: Whether to save payloads to JSON files
            output_dir: Directory to save output files
            **kwargs: Additional arguments for create_payloads
            
        Returns:
            Dictionary with processing results
        """
        print(f"Processing PDF: {pdf_path}")
        
        # Parse PDF
        print("Parsing PDF...")
        pages_data = self.parse_pdf(pdf_path)
        print(f"Extracted {len(pages_data)} pages")
        
        # Create chunks
        print("Creating chunks...")
        chunks = self.create_chunks(pages_data)
        print(f"Created {len(chunks)} chunks")
        
        # Create payloads
        print("Creating payloads...")
        payloads = self.create_payloads(pdf_path, chunks, **kwargs)
        print(f"Created {len(payloads)} payloads")
        
        results = {
            "pdf_path": pdf_path,
            "pages_count": len(pages_data),
            "chunks_count": len(chunks),
            "payloads": payloads
        }
        
        # Save payloads to JSON
        if save_payloads:
            os.makedirs(output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(pdf_path))[0]
            output_file = os.path.join(output_dir, f"{base_name}_payloads.json")
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(
                    [asdict(p) for p in payloads],
                    f,
                    indent=2,
                    ensure_ascii=False
                )
            print(f"Payloads saved to: {output_file}")
            results["output_file"] = output_file
        
        # Store in Qdrant
        if store_in_qdrant:
            print(f"Storing payloads in Qdrant collection '{self.collection_name}'...")
            qdrant_results = []
            for i, payload in enumerate(payloads):
                result = self.store_in_qdrant(payload)
                qdrant_results.append(result)
                if result["success"]:
                    print(f"  Chunk {i+1}/{len(payloads)}: Stored successfully (ID: {result['point_id'][:8]}...)")
                else:
                    print(f"  Chunk {i+1}/{len(payloads)}: Failed - {result.get('error')}")
            
            results["qdrant_results"] = qdrant_results
            success_count = sum(1 for r in qdrant_results if r["success"])
            print(f"Qdrant storage complete: {success_count}/{len(payloads)} successful")
        
        return results


def main():
    """
    Example usage of PDFChunker
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Process PDF and store chunks in Qdrant")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("--chunk-size", type=int, default=2500, help="Maximum chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=800, help="Overlap between chunks")
    parser.add_argument("--org-code", default="pm", help="Organization code")
    parser.add_argument("--workspace-id", default="77", help="Workspace ID")
    parser.add_argument("--customer-id", default="77", help="Customer ID")
    parser.add_argument("--category", default="document", help="Document category")
    parser.add_argument("--tags", default="pdf", help="Document tags")
    parser.add_argument("--qdrant-host", default="localhost", help="Qdrant host")
    parser.add_argument("--qdrant-port", type=int, default=6333, help="Qdrant port")
    parser.add_argument("--collection-name", default="all_coll", help="Qdrant collection name")
    parser.add_argument("--no-store", action="store_true", help="Don't store in Qdrant")
    parser.add_argument("--output-dir", default="output", help="Output directory for JSON files")
    parser.add_argument("--embedding-model", default="google", help="Embedding model: 'google' or SentenceTransformer model name")
    parser.add_argument("--google-api-key", help="Google API key (optional if set in .env)")
    
    args = parser.parse_args()
    
    # Initialize chunker
    chunker = PDFChunker(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        organization_code=args.org_code,
        workspace_id=args.workspace_id,
        customer_id=args.customer_id,
        qdrant_host=args.qdrant_host,
        qdrant_port=args.qdrant_port,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        google_api_key=args.google_api_key
    )
    
    # Process PDF
    results = chunker.process_pdf(
        pdf_path=args.pdf_path,
        store_in_qdrant=not args.no_store,
        save_payloads=True,
        output_dir=args.output_dir,
        category=args.category,
        tags=args.tags
    )
    
    print("\n" + "="*50)
    print("Processing Complete!")
    print("="*50)
    print(f"Pages processed: {results['pages_count']}")
    print(f"Chunks created: {results['chunks_count']}")
    if "output_file" in results:
        print(f"Output file: {results['output_file']}")
    if "qdrant_results" in results:
        success_count = sum(1 for r in results['qdrant_results'] if r['success'])
        print(f"Stored in Qdrant: {success_count}/{results['chunks_count']} chunks")


if __name__ == "__main__":
    main()
