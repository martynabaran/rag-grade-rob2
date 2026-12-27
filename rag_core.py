"""
rag_core.py — Shared RAG pipeline for GRADE and RoB2 chatbots.

Main steps:
  1. scrape_and_chunk(urls) or load_pdfs_and_chunk(pdf_paths) -> list[Document]
  2. build_index(docs)                                        -> FAISS vectorstore
  3. rag_answer(query, ...)                                   -> (answer: str, contexts: list[str])

The module keeps the new simplified architecture while supporting both web pages
and PDF-based sources.
"""

import re
import time
import os
import json
from pathlib import Path

from bs4 import BeautifulSoup

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from conflicts import CONFLICT_MARKER, find_conflicts, format_conflicts
from sources import CLASS_BONUS, CLASS_LABELS, CLASS_PARTIAL, resolve_source, source_class

# ---------------------------------------------------------------------------
# Embeddings (shared, loaded once)
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_embeddings: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        # Explicit CPU: on ZeroGPU Spaces the CUDA emulation leaves the model weights all zero.
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"}
        )
    return _embeddings


def _extract_authors(authors_raw) -> str:
    """Normalize SciPDF author metadata into a readable string."""
    if isinstance(authors_raw, list):
        return ", ".join(
            author.get("name") or author.get("full_name", "")
            for author in authors_raw
            if isinstance(author, dict)
        )
    return str(authors_raw or "")


# ---------------------------------------------------------------------------
# Web scraping
# ---------------------------------------------------------------------------

def fetch_visible_text(url: str, wait_time: int = 5) -> str:
    """Render a JavaScript-heavy page with headless Chrome and return visible text."""
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from webdriver_manager.chrome import ChromeDriverManager

    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()), options=options
    )
    try:
        driver.get(url)
        time.sleep(wait_time)
        page_source = driver.page_source
    finally:
        driver.quit()

    soup = BeautifulSoup(page_source, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    text = text.replace("\xa0", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# PDF parsing
# ---------------------------------------------------------------------------

def get_pdf_paths(folder: str | os.PathLike[str]) -> list[Path]:
    """Return a list of PDF file paths in the given folder."""
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise ValueError(f"Provided path is not a directory: {folder}")
    return sorted(folder_path.glob("*.pdf"))


def _document_to_dict(doc: Document) -> dict:
    return {
        "page_content": doc.page_content,
        "metadata": doc.metadata,
    }


def _document_from_dict(data: dict) -> Document:
    return Document(
        page_content=data["page_content"],
        metadata=data.get("metadata", {}),
    )


def _parsed_pdf_cache_path(
    pdf_path: str | os.PathLike[str],
    parsed_cache_dir: str | os.PathLike[str],
) -> Path:
    pdf_path = Path(pdf_path)
    parsed_cache_dir = Path(parsed_cache_dir)
    return parsed_cache_dir / f"{pdf_path.stem}.json"


def _index_state_path(cache_path: str | os.PathLike[str]) -> Path:
    return Path(cache_path) / "source_state.json"


def _build_source_state(
    urls: list[str] | None = None,
    pdf_paths: list[str] | list[os.PathLike[str]] | None = None,
    source_status: dict[str, str] | None = None,
) -> dict:
    state: dict = {
        "urls": list(urls or []),
        "pdfs": [str(Path(pdf_path)) for pdf_path in (pdf_paths or [])],
    }
    if source_status:
        state["status"] = dict(sorted(source_status.items()))
    return state


def _save_source_state(cache_path: str | os.PathLike[str], state: dict) -> None:
    state_path = _index_state_path(cache_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=True, indent=2))


def _load_source_state(cache_path: str | os.PathLike[str]) -> dict | None:
    state_path = _index_state_path(cache_path)
    if not state_path.exists():
        return None
    return json.loads(state_path.read_text())


def _classify_index_cache_state(
    cache_path: str | os.PathLike[str],
    urls: list[str] | None = None,
    pdf_paths: list[str] | list[os.PathLike[str]] | None = None,
    source_status: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    cache_dir = Path(cache_path)
    if not cache_dir.is_dir():
        return "missing", []

    saved_state = _load_source_state(cache_dir)
    if saved_state is None:
        return "rebuild", []

    current_state = _build_source_state(
        urls=urls, pdf_paths=pdf_paths, source_status=source_status
    )
    if saved_state == current_state:
        return "current", []

    if saved_state.get("urls", []) != current_state.get("urls", []):
        return "rebuild", []

    if saved_state.get("status") != current_state.get("status"):
        return "rebuild", []

    saved_pdfs = saved_state.get("pdfs", [])
    current_pdfs = current_state.get("pdfs", [])

    if any(pdf_path not in current_pdfs for pdf_path in saved_pdfs):
        return "rebuild", []

    new_pdfs = [pdf_path for pdf_path in current_pdfs if pdf_path not in saved_pdfs]
    if new_pdfs:
        return "append", new_pdfs

    return "rebuild", []


def _is_pdf_cache_stale(
    pdf_path: str | os.PathLike[str],
    cache_path: str | os.PathLike[str],
) -> bool:
    pdf_path = Path(pdf_path)
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return True
    return cache_path.stat().st_mtime < pdf_path.stat().st_mtime


def save_parsed_pdf_documents(
    documents: list[Document],
    cache_path: str | os.PathLike[str],
) -> None:
    """Save parsed PDF documents to a JSON cache file."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "documents": [_document_to_dict(doc) for doc in documents],
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2))


def load_parsed_pdf_documents(cache_path: str | os.PathLike[str]) -> list[Document]:
    """Load parsed PDF documents from a JSON cache file."""
    cache_path = Path(cache_path)
    payload = json.loads(cache_path.read_text())
    return [_document_from_dict(item) for item in payload.get("documents", [])]

def parse_pdf_to_documents(pdf_path: str | os.PathLike[str]) -> list[Document]:
    """
    Parse a PDF with SciPDF Parser and convert it to LangChain Documents.

    Output mirrors the old notebook logic:
    - one summary chunk with title/authors/abstract/pub date
    - one chunk per detected section
    """
    try:
        import scipdf  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PDF parsing requires the 'scipdf-parser' package. "
            "Install it before calling parse_pdf_to_documents()."
        ) from exc

    pdf_path = Path(pdf_path)
    article = scipdf.parse_pdf_to_dict(str(pdf_path))

    filename = pdf_path.name
    doc_id = pdf_path.stem
    title = article.get("title") or filename
    authors = _extract_authors(article.get("authors"))
    abstract = article.get("abstract", "")
    pub_date = article.get("pub_date", "")

    documents: list[Document] = []

    summary = (
        f"Title: {title}\n"
        f"Authors: {authors}\n"
        f"Abstract: {abstract}\n"
        f"PubDate: {pub_date}"
    )
    documents.append(
        Document(
            page_content=summary,
            metadata={
                "source": filename,
                "source_type": "pdf",
                "doc_id": doc_id,
                "title": title,
                "authors": authors,
                "pub_date": pub_date,
                "type": "summary",
            },
        )
    )

    sections = article.get("sections") or []
    for idx, section in enumerate(sections, 1):
        heading = section.get("heading") or f"Section {idx}"
        body = section.get("text") or ""
        if not body.strip():
            continue

        documents.append(
            Document(
                page_content=f"{heading}\n{body}",
                metadata={
                    "source": filename,
                    "source_type": "pdf",
                    "doc_id": doc_id,
                    "title": title,
                    "authors": authors,
                    "pub_date": pub_date,
                    "section": heading,
                    "type": "section",
                },
            )
        )

    return documents


def load_pdfs_and_chunk(
    pdf_paths: list[str] | list[os.PathLike[str]],
    parsed_cache_dir: str | os.PathLike[str] | None = None,
) -> list[Document]:
    """
    Parse multiple PDFs and return one combined list of Documents.

    If `parsed_cache_dir` is provided, parsed JSON files are reused unless the
    source PDF is missing from cache or newer than its cache file.
    """
    documents: list[Document] = []
    cache_dir = Path(parsed_cache_dir) if parsed_cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in pdf_paths:
        pdf_path = Path(pdf_path)
        cache_path = (
            _parsed_pdf_cache_path(pdf_path, cache_dir) if cache_dir else None
        )

        if cache_path and not _is_pdf_cache_stale(pdf_path, cache_path):
            print(f"  Loading parsed PDF from cache: {pdf_path.name}")
            try:
                pdf_docs = load_parsed_pdf_documents(cache_path)
            except Exception as exc:
                print(f"  WARNING: failed to load cache for {pdf_path}: {exc}")
                pdf_docs = []
            else:
                documents.extend(pdf_docs)
                print(f"    -> {len(pdf_docs)} documents")
                continue

        print(f"  Parsing PDF: {pdf_path}")
        try:
            pdf_docs = parse_pdf_to_documents(pdf_path)
        except Exception as exc:
            print(f"  WARNING: failed to parse {pdf_path}: {exc}")
            # Fall back to an existing parse (e.g. mtimes reset by a git checkout)
            if cache_path and cache_path.exists():
                print(f"  Using existing parsed cache: {cache_path}")
                pdf_docs = load_parsed_pdf_documents(cache_path)
                documents.extend(pdf_docs)
                print(f"    -> {len(pdf_docs)} documents")
            continue

        if cache_path:
            try:
                save_parsed_pdf_documents(pdf_docs, cache_path)
            except Exception as exc:
                print(f"  WARNING: failed to save cache for {pdf_path}: {exc}")

        documents.extend(pdf_docs)
        print(f"    -> {len(pdf_docs)} documents")

    print(f"Total documents: {len(documents)}")
    return documents


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping character-level chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def scrape_and_chunk(
    urls: list[str],
    chunk_size: int = 800,
    overlap: int = 100,
    wait_time: int = 5,
) -> list[Document]:
    """
    Scrape each URL, chunk the text, and return LangChain Documents
    with metadata (source URL).
    """
    documents = []
    for url in urls:
        print(f"  Scraping: {url}")
        try:
            text = fetch_visible_text(url, wait_time=wait_time)
        except Exception as exc:
            print(f"  WARNING: failed to fetch {url}: {exc}")
            continue

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for i, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": url,
                        "source_type": "web",
                        "chunk_index": i,
                    },
                )
            )
        print(f"    -> {len(chunks)} chunks")

    print(f"Total documents: {len(documents)}")
    return documents


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def _tag_source_status(
    documents: list[Document],
    source_status: dict[str, str] | None,
) -> list[Document]:
    """Store each chunk's up-to-date status (default "current") in its metadata."""
    status_map = source_status or {}
    for doc in documents:
        doc.metadata["status"] = status_map.get(doc.metadata.get("source", ""), "current")
    return documents


def build_index(documents: list[Document]) -> FAISS:
    """Build a FAISS vector index from a list of Documents."""
    return FAISS.from_documents(documents, get_embeddings())


def load_or_build_index(
    urls: list[str] | None = None,
    pdf_paths: list[str] | list[os.PathLike[str]] | None = None,
    cache_path: str | None = None,
    parsed_pdf_cache_dir: str | os.PathLike[str] | None = None,
    source_status: dict[str, str] | None = None,
    **scrape_kwargs,
) -> FAISS:
    """
    Build the index (optionally saving/loading a local FAISS cache).
    If the cache matches current sources, load it.
    If only new PDFs were added, append them to the existing index.
    Otherwise rebuild from scratch.

    `source_status` maps a source (PDF file name or URL) to its up-to-date status;
    it is stored as `metadata["status"]` on every chunk (default "current").
    """
    if cache_path:
        cache_status, new_pdf_paths = _classify_index_cache_state(
            cache_path,
            urls=urls,
            pdf_paths=pdf_paths,
            source_status=source_status,
        )

        if cache_status == "current":
            print(f"Loading index from cache: {cache_path}")
            return FAISS.load_local(
                cache_path, get_embeddings(), allow_dangerous_deserialization=True
            )

        if cache_status == "append":
            print(f"Loading index from cache: {cache_path}")
            index = FAISS.load_local(
                cache_path, get_embeddings(), allow_dangerous_deserialization=True
            )
            print(f"Detected {len(new_pdf_paths)} new PDF(s). Updating index...")
            new_docs = load_pdfs_and_chunk(
                new_pdf_paths,
                parsed_cache_dir=parsed_pdf_cache_dir,
            )
            if new_docs:
                index.add_documents(_tag_source_status(new_docs, source_status))
                index.save_local(cache_path)
                source_state = _build_source_state(
                    urls=urls, pdf_paths=pdf_paths, source_status=source_status
                )
                _save_source_state(cache_path, source_state)
                print(f"Index updated and saved to: {cache_path}")
            return index

        if cache_status == "rebuild":
            print(f"Cache at {cache_path} is outdated. Rebuilding index...")

    print("Building index from scratch...")
    docs: list[Document] = []

    if urls:
        docs.extend(scrape_and_chunk(urls, **scrape_kwargs))
    if pdf_paths:
        docs.extend(
            load_pdfs_and_chunk(pdf_paths, parsed_cache_dir=parsed_pdf_cache_dir)
        )

    if not docs:
        raise ValueError("No sources provided. Pass at least one URL or PDF path.")

    index = build_index(_tag_source_status(docs, source_status))

    # Do not cache an incomplete index: the next run would treat it as current.
    loaded = {doc.metadata.get("source") for doc in docs}
    missing = [url for url in (urls or []) if url not in loaded]
    missing += [p.name for p in map(Path, pdf_paths or []) if p.name not in loaded]
    if missing:
        print(f"WARNING: {len(missing)} source(s) failed to load, index not cached: {missing}")
    elif cache_path:
        index.save_local(cache_path)
        source_state = _build_source_state(
            urls=urls, pdf_paths=pdf_paths, source_status=source_status
        )
        _save_source_state(cache_path, source_state)
        print(f"Index saved to: {cache_path}")

    return index


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert assistant. Answer the user's question based ONLY on the "
    "retrieved context below. Do not fabricate or speculate beyond what is in the "
    "context. If the context does not contain enough information to answer "
    "confidently, say so explicitly. Cite which part of the context supports each "
    "claim where possible."
)


# Out-of-scope handling (used by rag_answer_with_sources)
NO_ANSWER_MARKER = "[NO_ANSWER]"
NO_ANSWER_INSTRUCTION = (
    f"\n\nIf the context does not contain the information needed to answer the question, "
    f"start your reply with {NO_ANSWER_MARKER} and briefly say that the question is outside "
    "the available sources. Do not use this marker in any other case."
)
OUT_OF_SCOPE_ANSWER = (
    "I could not find information about this in the knowledge base, so I cannot answer it. "
    "Please ask a question about the topics covered by this assistant."
)
# Maximum L2 distance (all-MiniLM-L6-v2) between the query and its closest chunk for the
# question to count as in scope. Tuned with tune_relevance_threshold.py: no in-scope
# evaluation question exceeds it in either domain.
MAX_RELEVANCE_DISTANCE = 1.35

PRIORITY_INSTRUCTION = (
    "\n\nEvery context passage is labelled with its source. The GRADE Book is the most up-to-date "
    "source: where passages disagree, follow it (then current documents) and say that the "
    "sources disagree. Do not copy the bracketed labels into your answer."
)
FALLBACK_NOTICE = (
    "ℹ️ *The GRADE Book and current articles do not cover this. The answer below relies on "
    "articles marked partially up-to-date.*"
)
CHECK_EXTRA_PASSAGES = 3      # passages of the other tier shown to the conflict checker
CHECK_PASSAGE_CHARS = 4000


def rag_answer(
    query: str,
    index: FAISS,
    llm: ChatOpenAI,
    k: int = 5,
    system_prompt: str = SYSTEM_PROMPT,
) -> tuple[str, list[str]]:
    """
    Retrieve top-k chunks for `query`, then generate an answer with `llm`.

    Returns:
        answer   — the LLM-generated answer string
        contexts — list of retrieved chunk texts (for evaluation)
    """
    docs = index.similarity_search(query, k=k)
    contexts = [doc.page_content for doc in docs]
    sources = list({doc.metadata.get("source", "") for doc in docs})

    context_block = "\n\n---\n\n".join(contexts)
    prompt = (
        f"{system_prompt}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n\nAnswer:"
    )

    response = llm.invoke(prompt)
    answer = response.content if hasattr(response, "content") else str(response)
    return answer, contexts


def _extract_content_str(content) -> str:
    """Normalise a Gradio message content value to a plain string.

    Gradio 5+ may pass content as a list of block dicts rather than a str.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or "")
            elif isinstance(block, str):
                parts.append(block)
        return " ".join(p for p in parts if p)
    return str(content)


def _build_history_block(history: list[dict], max_turns: int = 6) -> str:
    """
    Format the last `max_turns` messages from Gradio chat history into a
    plain-text block for inclusion in the LLM prompt.

    Each entry in `history` is {"role": "user"|"assistant", "content": "..."}.
    Source blocks appended to assistant messages are stripped before inclusion.
    """
    if not history:
        return ""
    recent = history[-max_turns:]
    lines = ["Conversation history:"]
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = _extract_content_str(msg["content"])
        # Strip appended warning / sources blocks so the LLM sees only the answer text
        for marker in (CONFLICT_MARKER, "\n\n---\n📚 **Sources:**"):
            cut = content.find(marker)
            if cut != -1:
                content = content[:cut]
        # Truncate very long turns to keep prompt size reasonable
        if len(content) > 600:
            content = content[:600] + "…"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _doc_class(doc: Document) -> str:
    return source_class(doc.metadata.get("source", ""), doc.metadata.get("status"))


# The embedding model does not know the abbreviation, so "What are the domains of RoB 2?" looked
# unrelated to the guidance and was refused as out of scope.
_ROB_ABBREVIATION = re.compile(r"\brob(?:\s?-?\s?2(?:\.0)?)?\b", re.IGNORECASE)


def expand_abbreviations(query: str) -> str:
    """Spell out abbreviations in a search query (the LLM still sees the original question)."""
    return _ROB_ABBREVIATION.sub("risk of bias", query)


def retrieve_tiers(
    query: str, index: FAISS, k: int = 5
) -> tuple[list[tuple[Document, float]], list[tuple[Document, float]]]:
    """Top-k (document, distance) of the primary sources and of the partially up-to-date ones.

    Both lists are ranked by distance minus the class bonus (see sources.CLASS_BONUS); the
    returned distance is the raw one, used for the relevance threshold.
    """
    results = index.similarity_search_with_score(query, k=index.index.ntotal)
    results.sort(key=lambda r: r[1] - CLASS_BONUS[_doc_class(r[0])])
    primary = [r for r in results if _doc_class(r[0]) != CLASS_PARTIAL]
    partial = [r for r in results if _doc_class(r[0]) == CLASS_PARTIAL]
    return primary[:k], partial[:k]


def _relevant(results: list, max_distance: float | None) -> bool:
    if not results:
        return False
    return max_distance is None or min(score for _, score in results) <= max_distance


def rag_answer_with_sources(
    query: str,
    index: FAISS,
    llm: ChatOpenAI,
    k: int = 5,
    system_prompt: str = SYSTEM_PROMPT,
    history: list[dict] | None = None,
    max_distance: float | None = MAX_RELEVANCE_DISTANCE,
    domain: str = "GRADE",
    conflict_llm: ChatOpenAI | None = None,
) -> tuple[str, list[str], list[str]]:
    """
    Retrieve top-k chunks for `query`, generate an answer, and return sources.

    Primary sources (GRADE Book, current documents) are tried first. Partially up-to-date
    articles are used only if the primary ones are not relevant or the LLM finds no answer in
    them; such an answer starts with FALLBACK_NOTICE.

    Out-of-scope questions return no sources:
      - if no chunk of either tier is within `max_distance`, the LLM is not called and a fixed
        refusal is returned with no contexts;
      - if the LLM replies with NO_ANSWER_MARKER for every tier tried, the marker is stripped.

    Args:
        history: optional Gradio-format message list for multi-turn context.
                 When provided, recent user turns enrich the FAISS query and
                 the conversation history is included in the LLM prompt.
        max_distance: relevance threshold; None disables it.
        domain: "GRADE" or "RoB2", used for the source titles.
        conflict_llm: if given, contradictions between sources are flagged under the answer.

    Returns:
        answer   — the LLM-generated answer string
        contexts — list of retrieved chunk texts (for evaluation)
        sources  — deduplicated list of source identifiers from chunk metadata,
                   empty when the question is out of scope
    """
    # Enrich the retrieval query with the last two user turns so follow-up
    # questions like "What about imprecision?" resolve correctly in FAISS.
    if history:
        prior_user = [
            _extract_content_str(m["content"])
            for m in history if m["role"] == "user"
        ][-2:]
        retrieval_query = " ".join(prior_user + [query])
    else:
        retrieval_query = query

    primary, partial = retrieve_tiers(expand_abbreviations(retrieval_query), index, k=k)
    tiers = [
        (results, other, is_fallback)
        for results, other, is_fallback in ((primary, partial, False), (partial, primary, True))
        if _relevant(results, max_distance)
    ]
    if not tiers:
        return OUT_OF_SCOPE_ANSWER, [], []

    history_block = _build_history_block(history or [])

    def title(doc: Document) -> str:
        return resolve_source(domain, doc.metadata.get("source", ""))["title"]

    for results, other, is_fallback in tiers:
        docs = [doc for doc, _ in results]
        contexts = [doc.page_content for doc in docs]
        context_block = "\n\n---\n\n".join(
            f"[{title(d)} - {CLASS_LABELS[_doc_class(d)]}]\n{d.page_content}" for d in docs
        )
        prompt = f"{system_prompt}{PRIORITY_INSTRUCTION}{NO_ANSWER_INSTRUCTION}\n\n"
        if history_block:
            prompt += f"{history_block}\n\n"
        prompt += f"Context:\n{context_block}\n\nQuestion: {query}\n\nAnswer:"

        response = llm.invoke(prompt)
        answer = _extract_content_str(getattr(response, "content", response))
        if NO_ANSWER_MARKER not in answer:
            break
    else:
        return answer.replace(NO_ANSWER_MARKER, "").strip(), contexts, []

    sources = [s for s in dict.fromkeys(d.metadata.get("source", "") for d in docs) if s]
    if is_fallback:
        answer = f"{FALLBACK_NOTICE}\n\n{answer}"

    if conflict_llm is not None:
        extra = [
            doc for doc, score in other[:CHECK_EXTRA_PASSAGES]
            if max_distance is None or score <= max_distance
        ]
        passages = [
            {
                "source": d.metadata.get("source", ""),
                "title": title(d),
                "text": d.page_content[:CHECK_PASSAGE_CHARS],
            }
            for d in docs + extra
        ]
        found = find_conflicts(query, passages, conflict_llm)
        answer += format_conflicts(found)
        # A source quoted in a warning must appear in the Sources list too.
        for conflict in found:
            for side in ("a", "b"):
                if conflict[side]["source"] not in sources:
                    sources.append(conflict[side]["source"])

    return answer, contexts, sources


# ---------------------------------------------------------------------------
# Convenience: build LLM from env
# ---------------------------------------------------------------------------

def build_llm(
    model_name: str | None = None,
    model_env_var: str = "MODEL_NAME",
    base_url: str = "https://openrouter.ai/api/v1",
    api_key_env_var: str = "OPENROUTER_API_KEY",
    temperature: float = 0.0,
) -> ChatOpenAI:
    """
    Build a ChatOpenAI instance pointed at OpenRouter.

    Pass `model_name` directly to override the MODEL_NAME env var.
    """
    model = model_name or os.getenv(model_env_var)
    params: dict = {}
    if model and model.startswith("openai/gpt-oss"):
        # Reasoning model: low effort keeps latency and billed reasoning tokens small.
        params["extra_body"] = {"reasoning": {"effort": "low"}}
    return ChatOpenAI(
        base_url=base_url,
        api_key=os.getenv(api_key_env_var),
        model=model,
        temperature=temperature,
        **params,
    )
