"""
LangChain RAG Chain with Hybrid Search and Output Parsers.

Supports structured and text output parsing using a configured live LLM provider.
"""

import logging
from typing import List, Dict, Any, Union, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from ..config import settings
from ..resilience import retry_sync

logger = logging.getLogger(__name__)
from ..parsers.output_parsers import (
    RAGResponse,
    Citation,
    rag_pydantic_parser,
    rag_string_parser,
    get_format_instructions,
)
from ..retrieval.hybrid_retriever import PineconeHybridRetriever, HybridSearchResult


def format_retrieved_documents(docs: Union[List[Document], List[HybridSearchResult]]) -> str:
    """Formats retrieved chunks into numbered context blocks with metadata for the LLM."""
    formatted_chunks = []
    for i, doc in enumerate(docs, 1):
        if isinstance(doc, HybridSearchResult):
            source = doc.metadata.get("source", "unknown")
            chunk_id = doc.id
            score = f"{doc.score:.4f}"
            content = doc.content
        else:
            source = doc.metadata.get("source", "unknown")
            chunk_id = doc.metadata.get("chunk_id", doc.metadata.get("id", f"chunk_{i}"))
            score = f"{doc.metadata.get('hybrid_score', 0.0):.4f}"
            content = doc.page_content

        chunk_header = f"[Source: {source} | Chunk ID: {chunk_id} | Hybrid Score: {score}]"
        formatted_chunks.append(f"{chunk_header}\n{content.strip()}")

    return "\n\n---\n\n".join(formatted_chunks)


STRUCTURED_SYSTEM_PROMPT = """You are a precise, factual AI research assistant.
Answer the user's question using ONLY the retrieved document context provided below.

Strict Guidelines:
1. Ground every claim directly in the provided context passages.
2. In the citations list, cite the specific Source, Chunk ID, and exact supporting quote.
3. Assign a realistic confidence score (0.0 to 1.0) based on how comprehensively the context addresses the question.
4. Suggest 2-3 logical, insightful follow-up questions.
5. If the context does not contain sufficient information, state that clearly and assign a low confidence score.

{format_instructions}
"""

TEXT_SYSTEM_PROMPT = """You are a helpful, accurate AI research assistant.
Answer the user's question clearly and concisely based on the following retrieved context.
If the context does not provide the answer, acknowledge that honestly.
"""

SUMMARY_SYSTEM_PROMPT = """You answer customer questions using only the retrieved document passages.
Write a concise summary that directly addresses the customer's message.
Put an inline citation after every factual claim, using exactly [source#chunk_id] from the supplied context.
Use only source and chunk IDs present in that context. Never invent citations or supporting details.
If the documents do not answer the question, say so clearly and do not infer an answer.
Return only the summary text, with inline citations. Do not add a separate references section.
"""


class RAGChain:
    """End-to-end RAG Chain combining Pinecone Hybrid Retriever,

    Prompt Templates, and LangChain Output Parsers.
    """

    def __init__(
        self,
        retriever: PineconeHybridRetriever,
        llm: Any = None,
        structured: bool = True,
    ):
        self.retriever = retriever
        self.structured = structured

        if llm is not None:
            self.llm = llm
        else:
            self.llm = self._configured_llm()

        if self.structured:
            self.parser = rag_pydantic_parser
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", STRUCTURED_SYSTEM_PROMPT),
                ("human", "Context:\n{context}\n\nQuestion: {question}"),
            ]).partial(format_instructions=get_format_instructions())
        else:
            self.parser = rag_string_parser
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", TEXT_SYSTEM_PROMPT),
                ("human", "Context:\n{context}\n\nQuestion: {question}"),
            ])

    @staticmethod
    def _configured_llm():
        provider = settings.llm_provider
        if provider == "groq":
            if not settings.groq_api_key or "your_" in settings.groq_api_key.lower() or "..." in settings.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is required because LLM_PROVIDER=groq")
            from langchain_groq import ChatGroq
            return ChatGroq(
                model=settings.groq_vlm_model,
                temperature=0.0,
                api_key=settings.groq_api_key,
                timeout=settings.request_timeout,
                max_retries=0,
            )
        if provider == "openai":
            if not settings.openai_api_key or "your_" in settings.openai_api_key.lower() or "..." in settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is required because LLM_PROVIDER=openai")
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=settings.openai_model_name,
                temperature=0.0,
                api_key=settings.openai_api_key,
                timeout=settings.request_timeout,
                max_retries=0,
            )
        raise RuntimeError(f"Unsupported LLM_PROVIDER '{provider}'")

    def query(
        self,
        question: str,
        alpha: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Runs the complete RAG pipeline:

        1. Hybrid Search (retrieves top_k chunks with alpha weighting)
        2. Context formatting
        3. Prompt synthesis & LLM call
        4. LangChain Output Parser validation
        """
        # 1. Retrieve chunks via hybrid search
        retrieved_results = self.retriever.hybrid_search(question, alpha=alpha, top_k=top_k)
        formatted_context = format_retrieved_documents(retrieved_results)

        # 2. Invoke LLM with Output Parser
        chain = self.prompt | self.llm | self.parser
        parsed_output = retry_sync(
            lambda: chain.invoke({
                "context": formatted_context,
                "question": question,
            }),
            operation="RAGChain.query",
            max_attempts=settings.max_retries,
            logger=logger,
        )

        return {
            "question": question,
            "alpha": alpha if alpha is not None else self.retriever.alpha,
            "retrieved_chunks": [r.to_document() for r in retrieved_results],
            "response": parsed_output,
        }

    def summarize_retrieved(
        self,
        question: str,
        retrieved_results: List[HybridSearchResult],
    ) -> str:
        """Summarize already-retrieved chunks, preserving their citation identifiers."""
        if not retrieved_results:
            return "I couldn't find relevant information in the knowledge base to answer this question."

        context = format_retrieved_documents(retrieved_results)
        prompt = ChatPromptTemplate.from_messages([
            ("system", SUMMARY_SYSTEM_PROMPT),
            ("human", "Customer message: {question}\n\nRetrieved documents:\n{context}"),
        ])
        chain = prompt | self.llm | rag_string_parser
        return str(
            retry_sync(
                lambda: chain.invoke({
                    "question": question,
                    "context": context,
                }),
                operation="RAGChain.summarize_retrieved",
                max_attempts=settings.max_retries,
                logger=logger,
            )
        ).strip()
