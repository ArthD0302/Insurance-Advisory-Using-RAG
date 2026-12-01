"""RAG Engine for policy clause indexing, retrieval, and grounded Q&A using ChromaDB and Google Gemini."""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables from .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

DEFAULT_POLICIES_DIR = PROJECT_ROOT / "data" / "raw_policies"
DEFAULT_CLAUSES_FILE = DEFAULT_POLICIES_DIR / "policy_clauses.txt"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "insurance_policy_clauses"

EMBEDDING_MODELS = [
    "gemini-embedding-2-preview",
    "text-embedding-004",
]
CHAT_MODEL_NAME = "gemini-2.5-flash"
FALLBACK_CHAT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.8-flash",
]

_CACHED_EMBEDDINGS: Optional[Tuple[GoogleGenerativeAIEmbeddings, str]] = None
_ACTIVE_CHAT_MODEL: Optional[str] = None




def get_gemini_api_key() -> str:
    """Retrieve GEMINI_API_KEY from environment variables (.env).

    Raises:
        ValueError: If GEMINI_API_KEY is missing or placeholder.
    """
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_") or api_key == "YOUR_API_KEY":
        raise ValueError(
            "GEMINI_API_KEY is missing or invalid in '.env'. "
            "Please configure a valid Google Gemini API key."
        )
    return api_key


def parse_policy_clauses_text(
    raw_text: str, source_name: str = "data/raw_policies/policy_clauses.txt"
) -> List[Document]:
    """Parse structured policy clause text into granular Document chunks with citation metadata.

    Supports both `=== HEADER ===` + `Section X.Y:` format and general text fallback.
    """
    if not raw_text or not raw_text.strip():
        return []

    documents: List[Document] = []
    header_pattern = re.compile(r"^===\s*(.+?)\s*===\s*$", re.MULTILINE)
    section_pattern = re.compile(r"^(Section\s+[\d\.]+:\s*.+)$", re.MULTILINE)

    current_policy = "General Policy Clauses"
    lines = raw_text.splitlines()
    current_section = "General Clause"
    buffer: List[str] = []

    def flush_chunk() -> None:
        if not buffer:
            return
        body = "\n".join(buffer).strip()
        if not body:
            return
        full_content = (
            f"Policy: {current_policy}\n"
            f"Clause: {current_section}\n"
            f"Details: {body}"
        )
        documents.append(
            Document(
                page_content=full_content,
                metadata={
                    "source": source_name,
                    "policy": current_policy,
                    "section": current_section,
                    "clause_body": body,
                },
            )
        )

    for line in lines:
        stripped = line.strip()
        header_match = header_pattern.match(stripped)
        if header_match:
            flush_chunk()
            buffer = []
            current_policy = header_match.group(1).strip()
            current_section = "Policy Overview"
            continue

        section_match = section_pattern.match(stripped)
        if section_match:
            flush_chunk()
            buffer = []
            current_section = section_match.group(1).strip()
            continue

        if stripped:
            buffer.append(stripped)

    flush_chunk()

    if not documents:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " "],
        )
        raw_docs = [
            Document(
                page_content=raw_text.strip(),
                metadata={
                    "source": source_name,
                    "policy": "Policy Document",
                    "section": "General",
                },
            )
        ]
        documents = splitter.split_documents(raw_docs)

    return documents


def load_policy_documents(
    policies_dir: Optional[Path | str] = None,
) -> List[Document]:
    """Load all policy documents (.txt and .pdf) from the raw_policies directory.

    Raises:
        FileNotFoundError: If the directory or policy files do not exist.
        ValueError: If no valid policy clauses could be extracted.
    """
    target_dir = Path(policies_dir) if policies_dir else DEFAULT_POLICIES_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(
            f"Policy directory not found at '{target_dir}'. "
            "Please ensure 'data/raw_policies/' exists."
        )

    all_docs: List[Document] = []
    txt_files = sorted(target_dir.glob("*.txt"))
    pdf_files = sorted(target_dir.glob("*.pdf"))

    if not txt_files and not pdf_files:
        raise FileNotFoundError(
            f"No policy documents (.txt or .pdf) found inside '{target_dir}'."
        )

    for txt_path in txt_files:
        raw_text = txt_path.read_text(encoding="utf-8")
        rel_source = f"data/raw_policies/{txt_path.name}"
        parsed = parse_policy_clauses_text(raw_text, source_name=rel_source)
        all_docs.extend(parsed)

    if pdf_files:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,
        )
        for pdf_path in pdf_files:
            loader = PyPDFLoader(str(pdf_path))
            pdf_docs = loader.load()
            for doc in pdf_docs:
                page_num = doc.metadata.get("page", 0) + 1
                doc.metadata["source"] = f"data/raw_policies/{pdf_path.name}"
                doc.metadata["policy"] = pdf_path.stem.replace("_", " ").title()
                doc.metadata["section"] = f"Page {page_num}"
            all_docs.extend(splitter.split_documents(pdf_docs))

    if not all_docs:
        raise ValueError(
            f"Policy files in '{target_dir}' are empty or contained no readable clauses."
        )

    return all_docs


def get_embeddings_client(
    preferred_model: Optional[str] = None,
) -> Tuple[GoogleGenerativeAIEmbeddings, str]:
    """Initialize GoogleGenerativeAIEmbeddings using 'gemini-embedding-2-preview' or 'text-embedding-004'.

    Automatically tests embedding generation and falls back between configured models if needed.
    """
    global _CACHED_EMBEDDINGS
    if _CACHED_EMBEDDINGS is not None and preferred_model is None:
        return _CACHED_EMBEDDINGS

    api_key = get_gemini_api_key()
    candidates = (
        [preferred_model]
        if preferred_model
        else list(EMBEDDING_MODELS)
    )
    last_error: Optional[Exception] = None

    for model_name in candidates:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model=model_name,
                google_api_key=api_key,
            )
            # Perform a lightweight validation probe once
            embeddings.embed_query("health insurance policy clause")
            if preferred_model is None:
                _CACHED_EMBEDDINGS = (embeddings, model_name)
            return embeddings, model_name
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(
        f"Failed to initialize GoogleGenerativeAIEmbeddings with models {candidates}: {last_error}"
    )


def get_rag_status(
    policies_dir: Optional[Path | str] = None,
    persist_directory: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Return diagnostic status of policy documents and ChromaDB index."""
    try:
        docs = load_policy_documents(policies_dir=policies_dir)
        chroma_dir = Path(persist_directory) if persist_directory else DEFAULT_CHROMA_DIR
        return {
            "ready": True,
            "clause_count": len(docs),
            "chroma_dir": str(chroma_dir),
            "chat_model": CHAT_MODEL_NAME,
            "embedding_models": EMBEDDING_MODELS,
            "error": None,
        }
    except Exception as exc:
        return {
            "ready": False,
            "clause_count": 0,
            "chroma_dir": str(DEFAULT_CHROMA_DIR),
            "chat_model": CHAT_MODEL_NAME,
            "embedding_models": EMBEDDING_MODELS,
            "error": str(exc),
        }



def get_chat_llm(model_name: str = CHAT_MODEL_NAME) -> ChatGoogleGenerativeAI:
    """Initialize ChatGoogleGenerativeAI with gemini-2.5-flash (or specified model)."""
    api_key = get_gemini_api_key()
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.1,
        max_retries=1,
    )


def _invoke_with_chat_fallback(
    prompt: ChatPromptTemplate, payload: Dict[str, Any]
) -> Any:
    """Invoke the prompt with ChatGoogleGenerativeAI('gemini-2.5-flash'), falling back if unavailable."""
    global _ACTIVE_CHAT_MODEL
    candidates = (
        [_ACTIVE_CHAT_MODEL] + [m for m in FALLBACK_CHAT_MODELS if m != _ACTIVE_CHAT_MODEL]
        if _ACTIVE_CHAT_MODEL
        else list(FALLBACK_CHAT_MODELS)
    )
    last_exc: Optional[Exception] = None
    for model_name in candidates:
        try:
            llm = get_chat_llm(model_name=model_name)
            chain = prompt | llm
            result = chain.invoke(payload)
            _ACTIVE_CHAT_MODEL = model_name
            return result
        except Exception as exc:
            last_exc = exc
            continue
    if last_exc:
        raise last_exc
    raise RuntimeError("No chat models available.")



def build_or_load_vectorstore(
    policies_dir: Optional[Path | str] = None,
    persist_directory: Optional[Path | str] = None,
    force_rebuild: bool = False,
) -> Chroma:
    """Build or load the ChromaDB vector store for policy clauses.

    Args:
        policies_dir: Directory containing raw policy files.
        persist_directory: Directory where ChromaDB persists embeddings.
        force_rebuild: If True, clears and re-indexes the collection from source files.

    Returns:
        Initialized Chroma vector store instance.
    """
    documents = load_policy_documents(policies_dir=policies_dir)
    embeddings, _ = get_embeddings_client()
    chroma_dir = Path(persist_directory) if persist_directory else DEFAULT_CHROMA_DIR
    chroma_dir.mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(chroma_dir),
    )

    existing_count = vectorstore._collection.count()
    if force_rebuild and existing_count > 0:
        existing_ids = vectorstore._collection.get().get("ids", [])
        if existing_ids:
            vectorstore._collection.delete(ids=existing_ids)
        existing_count = 0

    if existing_count == 0:
        ids = [f"clause_{idx}" for idx in range(len(documents))]
        vectorstore.add_documents(documents=documents, ids=ids)

    return vectorstore


def query_policy_clauses(
    query: str,
    top_k: int = 4,
    insurer_filter: Optional[str] = None,
    policies_dir: Optional[Path | str] = None,
    persist_directory: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Execute a RAG query over policy clauses and return a grounded response with source citations.

    Args:
        query: User's natural language question about policy clauses or jargon.
        top_k: Number of relevant clause chunks to retrieve.
        insurer_filter: Optional insurer/policy substring filter.
        policies_dir: Optional custom directory for raw policies.
        persist_directory: Optional custom ChromaDB persistence directory.

    Returns:
        Dict with keys:
          - answer (str): Grounded answer generated by Gemini 2.5 Flash.
          - citations (List[Dict]): List of retrieved source clauses with metadata.
          - error (Optional[str]): Error message if query or file loading failed.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {
            "answer": "",
            "citations": [],
            "error": "Please enter a non-empty question regarding policy clauses or insurance jargon.",
        }

    try:
        vectorstore = build_or_load_vectorstore(
            policies_dir=policies_dir,
            persist_directory=persist_directory,
            force_rebuild=False,
        )

        # Retrieve relevant chunks with similarity scores
        retrieved_with_scores = vectorstore.similarity_search_with_relevance_scores(
            cleaned_query, k=max(top_k, 4)
        )

        if insurer_filter and insurer_filter.strip() and insurer_filter != "All Policies":
            filtered = [
                (doc, score)
                for doc, score in retrieved_with_scores
                if insurer_filter.lower() in doc.metadata.get("policy", "").lower()
            ]
            if filtered:
                retrieved_with_scores = filtered

        retrieved_with_scores = retrieved_with_scores[:top_k]

        if not retrieved_with_scores:
            return {
                "answer": "No matching policy clauses were found in the knowledge base for your query.",
                "citations": [],
                "error": None,
            }

        citations: List[Dict[str, Any]] = []
        context_blocks: List[str] = []

        for idx, (doc, score) in enumerate(retrieved_with_scores, start=1):
            policy_name = doc.metadata.get("policy", "Policy Document")
            section_name = doc.metadata.get("section", "General Clause")
            source_file = doc.metadata.get("source", "data/raw_policies/policy_clauses.txt")
            clause_body = doc.metadata.get("clause_body", doc.page_content)

            citations.append(
                {
                    "citation_id": f"[{idx}]",
                    "policy": policy_name,
                    "section": section_name,
                    "source": source_file,
                    "excerpt": clause_body,
                    "relevance_score": round(float(score), 3),
                }
            )
            context_blocks.append(
                f"Citation [{idx}] | Policy: {policy_name} | {section_name} (Source: {source_file}):\n"
                f"{clause_body}"
            )

        formatted_context = "\n\n".join(context_blocks)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert, IRDAI-compliant Health Insurance Policy & Jargon Advisor. "
                    "Answer the user's question strictly using the provided policy clause excerpts. "
                    "Explain any insurance jargon (e.g., proportionate deduction, PED waiting period, "
                    "co-payment, restoration/secure benefit) in clear, plain English. "
                    "Always cite your sources inline using the bracketed citation numbers like [1], [2] "
                    "and explicitly mention the policy name and section number. "
                    "If the answer is not covered in the provided clauses, state that clearly without guessing.",
                ),
                (
                    "human",
                    "Retrieved Policy Clauses:\n{context}\n\n"
                    "User Question: {question}\n\n"
                    "Provide a clear, well-structured answer with grounded citations:",
                ),
            ]
        )

        response = _invoke_with_chat_fallback(
            prompt,
            {
                "context": formatted_context,
                "question": cleaned_query,
            },
        )

        if hasattr(response, "content"):
            content = response.content
            if isinstance(content, list):
                answer_text = "".join(
                    part.get("text", str(part)) if isinstance(part, dict) else str(part)
                    for part in content
                )
            else:
                answer_text = str(content)
        else:
            answer_text = str(response)


        return {
            "answer": answer_text,
            "citations": citations,
            "error": None,
        }

    except FileNotFoundError as fnf_err:
        return {
            "answer": "",
            "citations": [],
            "error": str(fnf_err),
        }
    except Exception as exc:
        return {
            "answer": "",
            "citations": [],
            "error": f"RAG retrieval error: {exc}",
        }
