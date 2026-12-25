"""
Vision-Language Model (VLM) Image Parser using langchain-groq.

Processes image files (.png, .jpg, .jpeg, .webp, .bmp) using Groq's multimodal VLM
(default: qwen/qwen3.8-27b) via the langchain-groq library into structured LangChain Documents.
"""

import base64
import logging
import mimetypes
from pathlib import Path
from typing import List, Optional, Union

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from ..config import settings
from ..resilience import retry_sync

logger = logging.getLogger(__name__)


VLM_IMAGE_EXTRACTION_PROMPT = """You are an advanced optical character recognition (OCR) and visual document analysis engine.
Carefully examine this image and perform the following tasks:
1. Transcribe all readable text, titles, paragraphs, bullet points, numbers, and labels verbatim in clean Markdown format.
2. If the image contains tables, transcribe them as formatted Markdown tables.
3. If the image contains diagrams, architecture flowcharts, infographics, or charts, describe the visual hierarchy, entities, and flow relationships in clear, precise detail.
4. Output the complete extracted text and visual synthesis cleanly without any preamble."""


class VLMImageParser:
    """Parses image files using Groq VLM (qwen/qwen3.8-27b) via langchain-groq."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ):
        self.provider = settings.llm_provider
        self.api_key = api_key or (
            settings.groq_api_key if self.provider == "groq" else settings.openai_api_key
        )
        self.model = model or (
            settings.groq_vlm_model if self.provider == "groq" else settings.openai_model_name
        )
        self.max_tokens = max_tokens or settings.vlm_max_tokens or 1024
        if not self.api_key or "your_" in self.api_key.lower() or "..." in self.api_key:
            raise RuntimeError(f"A live {self.provider} API key is required for image parsing")
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            if self.provider == "groq":
                from langchain_groq import ChatGroq
                self._llm = ChatGroq(
                    model=self.model,
                    api_key=self.api_key,
                    temperature=0.1,
                    max_tokens=self.max_tokens,
                    timeout=max(settings.request_timeout, 45.0),
                    max_retries=0,
                )
            elif self.provider == "openai":
                from langchain_openai import ChatOpenAI
                self._llm = ChatOpenAI(
                    model=self.model,
                    api_key=self.api_key,
                    temperature=0.1,
                    max_tokens=self.max_tokens,
                    timeout=max(settings.request_timeout, 45.0),
                    max_retries=0,
                )
            else:
                raise RuntimeError(f"Unsupported vision model provider '{self.provider}'")
        return self._llm

    def _reset_llm(self, *_args) -> None:
        self._llm = None

    def parse_image_file(self, file_path: Union[str, Path]) -> List[Document]:
        """Loads an image from disk and processes it with the VLM."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")

        image_bytes = path.read_bytes()
        return self.parse_image_bytes(image_bytes, filename=path.name)

    def parse_image_bytes(self, image_bytes: bytes, filename: str = "image.png") -> List[Document]:
        """Processes raw image bytes through Groq VLM using langchain-groq."""
        ext = Path(filename).suffix.lower().lstrip(".")
        mime_type, _ = mimetypes.guess_type(filename)
        if not mime_type or not mime_type.startswith("image/"):
            mime_type = f"image/{ext}" if ext in ["png", "jpeg", "jpg", "webp", "gif", "bmp"] else "image/png"

        # Encode to Base64 data URL
        b64_encoded = base64.b64encode(image_bytes).decode("utf-8")
        data_uri = f"data:{mime_type};base64,{b64_encoded}"

        # Image content must be processed by the configured vision model.
        extracted_text = self._call_vlm(data_uri, filename)

        return [
            Document(
                page_content=extracted_text,
                metadata={
                    "source": filename,
                    "file_type": ext,
                    "mime_type": mime_type,
                    "parser": "langchain_groq_vlm",
                    "vlm_model": self.model,
                },
            )
        ]

    def _call_vlm(self, data_uri: str, filename: str) -> str:
        """Invokes the configured live vision model with retries."""
        msg = HumanMessage(
            content=[
                {"type": "text", "text": VLM_IMAGE_EXTRACTION_PROMPT},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]
        )

        def _invoke() -> str:
            response = self._get_llm().invoke([msg])
            content = str(response.content).strip()
            if not content:
                raise RuntimeError(f"The vision model returned no content for '{filename}'")
            return content

        try:
            return retry_sync(
                _invoke,
                operation=f"VLMImageParser ({filename})",
                max_attempts=settings.max_retries,
                logger=logger,
                on_retry=self._reset_llm,
            )
        except Exception as e:
            raise RuntimeError(f"Vision model analysis failed for '{filename}': {e}") from e
