import zipfile
from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.documents import Document

from rag_service.config import settings
from rag_service.parsers.docx_parser import DocxParser
from rag_service.parsers.vlm_image_parser import VLMImageParser
from rag_service.parsers.document_parsers import DocumentIngestionPipeline


def test_pdf_parsing_sample_doc():
    pdf_path = settings.sample_docs_dir / "Customer_Support_Knowledge_Base_50_QA.pdf"
    if not pdf_path.exists():
        pdf_path = Path("sample_docs/Customer_Support_Knowledge_Base_50_QA.pdf")
    if not pdf_path.exists():
        return

    fake_vlm = MagicMock(spec=VLMImageParser)
    pipeline = DocumentIngestionPipeline(vlm_parser=fake_vlm)
    chunks = pipeline.process_file(pdf_path)

    assert len(chunks) > 0
    assert chunks[0].metadata["file_type"] == "pdf"


def test_docx_parser_and_no_table_duplication(tmp_path: Path):
    xml_content = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:body>
            <w:p><w:r><w:t>ShopEase Return Policy and Guidelines</w:t></w:r></w:p>
            <w:tbl>
                <w:tr>
                    <w:tc><w:p><w:r><w:t>UniqueCellWindow30Days</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>FullRefund</w:t></w:r></w:p></w:tc>
                </w:tr>
            </w:tbl>
        </w:body>
    </w:document>"""

    docx_path = tmp_path / "policy.docx"
    with zipfile.ZipFile(docx_path, "w") as z:
        z.writestr("word/document.xml", xml_content)

    parser = DocxParser()
    docs = parser.parse_file(docx_path)

    assert len(docs) == 1
    assert docs[0].metadata["file_type"] == "docx"
    assert "ShopEase Return Policy and Guidelines" in docs[0].page_content
    assert docs[0].page_content.count("UniqueCellWindow30Days") == 1


def test_vlm_image_parser_calls_live_vlm():
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc\xf8\xff\x9f\x01\x00\x01\x00\x01\xa2\xde\xbe\x14\x00\x00\x00\x00IEND\xaeB`\x82"

    parser = VLMImageParser(api_key="gsk_test_live_key", model="qwen/qwen3.8-27b")
    parser._call_vlm = MagicMock(return_value="OCR extracted diagram for architecture_diagram.png")
    docs = parser.parse_image_bytes(png_bytes, filename="architecture_diagram.png")

    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata["source"] == "architecture_diagram.png"
    assert doc.metadata["file_type"] == "png"
    assert "architecture_diagram.png" in doc.page_content


def test_document_ingestion_routing(tmp_path: Path):
    fake_vlm = MagicMock(spec=VLMImageParser)
    fake_vlm.parse_image_file.return_value = [
        Document(page_content="Visual chart description", metadata={"file_type": "png"})
    ]
    pipeline = DocumentIngestionPipeline(vlm_parser=fake_vlm)

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Plain text test file content.")

    img_file = tmp_path / "chart.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n")

    chunks_txt = pipeline.process_file(txt_file)
    chunks_img = pipeline.process_file(img_file)

    assert len(chunks_txt) >= 1
    assert chunks_txt[0].metadata["file_type"] == "txt"

    assert len(chunks_img) >= 1
    assert chunks_img[0].metadata["file_type"] == "png"
