"""Document & Knowledge Workflows: PDF (born-digital + OCR), DOCX, TXT, MD, multi-passage cited Q&A, compare, and export."""

from __future__ import annotations

import difflib
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    workspace_id: str
    page_number: int
    section_name: str
    text: str
    tables: tuple[list[list[str]], ...] = ()
    ocr_used: bool = False
    ocr_confidence: Optional[float] = None
    quality_note: str = "ok"


@dataclass
class ExtractedDocument:
    doc_id: str
    workspace_id: str
    source_name: str
    file_type: str
    page_count: int
    chunks: list[DocumentChunk] = field(default_factory=list)
    ocr_used: bool = False
    ocr_uncertainty: Optional[str] = None


class DocumentEngine:
    """Real multi-format document extraction, OCR probing, multi-passage cited Q&A, comparison, and DOCX/MD export."""

    def __init__(self, max_bytes: int = 25 * 1024 * 1024, max_pages: int = 200) -> None:
        self.max_bytes = max_bytes
        self.max_pages = max_pages

    def probe_ocr_capabilities(self) -> dict[str, Any]:
        missing: list[str] = []
        tesseract_bin = shutil.which("tesseract")
        if not tesseract_bin:
            missing.append("tesseract-ocr binary")
        try:
            import pypdfium2  # noqa: F401
        except ImportError:
            missing.append("pypdfium2")
        langs: list[str] = []
        try:
            import pytesseract

            if tesseract_bin:
                langs = list(pytesseract.get_languages(config=""))
        except ImportError:
            missing.append("pytesseract")
        except Exception:
            pass

        eng_ready = "eng" in langs
        fas_ready = "fas" in langs
        if tesseract_bin and not fas_ready:
            missing.append("tesseract-ocr-fas (Persian language pack)")
        return {
            "available": bool(tesseract_bin and eng_ready and "pypdfium2" not in missing and "pytesseract" not in missing),
            "tesseract_bin": tesseract_bin,
            "languages": langs,
            "english_ready": eng_ready,
            "persian_ready": fas_ready,
            "missing": missing,
        }

    def ingest(
        self,
        file_path: Path,
        workspace_id: str = "default",
        doc_id: Optional[str] = None,
        ocr_lang: Optional[str] = None,
        tessdata_dir: Optional[Path] = None,
        tesseract_cmd: Optional[str] = None,
    ) -> ExtractedDocument:
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        if file_path.stat().st_size > self.max_bytes:
            raise ValueError(f"File exceeds max_bytes limit ({self.max_bytes})")

        did = doc_id or file_path.stem
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return self._ingest_pdf(file_path, workspace_id, did, ocr_lang=ocr_lang, tessdata_dir=tessdata_dir, tesseract_cmd=tesseract_cmd)
        if ext == ".docx":
            return self._ingest_docx(file_path, workspace_id, did)
        if ext in {".txt", ".md", ".markdown"}:
            return self._ingest_text(file_path, workspace_id, did, ext.lstrip("."))
        raise ValueError(f"Unsupported document type: {ext}")

    def _ingest_pdf(
        self,
        path: Path,
        workspace_id: str,
        doc_id: str,
        ocr_lang: Optional[str] = None,
        tessdata_dir: Optional[Path] = None,
        tesseract_cmd: Optional[str] = None,
    ) -> ExtractedDocument:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        total_pages = min(len(reader.pages), self.max_pages)
        chunks: list[DocumentChunk] = []
        any_ocr = False
        uncertainty_notes: list[str] = []

        for idx in range(total_pages):
            page_num = idx + 1
            text = (reader.pages[idx].extract_text() or "").strip()
            ocr_used = False
            conf: Optional[float] = None
            qnote = "born_digital"

            if len(text) < 20:
                ocr_text, conf, note = self._ocr_pdf_page(path, idx, ocr_lang=ocr_lang, tessdata_dir=tessdata_dir, tesseract_cmd=tesseract_cmd)
                if ocr_text:
                    text = ocr_text
                ocr_used = True
                any_ocr = True
                qnote = note
                if conf is not None and conf < 75.0:
                    uncertainty_notes.append(f"Page {page_num} OCR confidence {conf:.1f}% ({note})")
                elif not text:
                    uncertainty_notes.append(f"Page {page_num} unreadable ({note})")

            sec = self._detect_section(text, default=f"Page {page_num}")
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    workspace_id=workspace_id,
                    page_number=page_num,
                    section_name=sec,
                    text=text,
                    ocr_used=ocr_used,
                    ocr_confidence=conf,
                    quality_note=qnote,
                )
            )

        return ExtractedDocument(
            doc_id=doc_id,
            workspace_id=workspace_id,
            source_name=path.name,
            file_type="pdf",
            page_count=total_pages,
            chunks=chunks,
            ocr_used=any_ocr,
            ocr_uncertainty="; ".join(uncertainty_notes) if uncertainty_notes else None,
        )

    def _ocr_pdf_page(
        self,
        path: Path,
        page_index: int,
        ocr_lang: Optional[str] = None,
        tessdata_dir: Optional[Path] = None,
        tesseract_cmd: Optional[str] = None,
    ) -> tuple[str, Optional[float], str]:
        try:
            cfg = f"--tessdata-dir {tessdata_dir}" if tessdata_dir else ""
            # Check required language pack BEFORE rendering PDF so missing 'fas' refuses English fallback cleanly.
            langs: list[str] = []
            try:
                import pytesseract
                if tesseract_cmd:
                    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
                langs = list(pytesseract.get_languages(config=cfg))
            except Exception:
                langs = []
            if ocr_lang == "fas" and "fas" not in langs:
                return "", 0.0, "missing_fas_pack"

            import pypdfium2 as pdfium
            import pytesseract

            if tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            doc = pdfium.PdfDocument(str(path))
            page = doc[page_index]
            pil_img = page.render(scale=2.0).to_pil()
            if not langs:
                langs = list(pytesseract.get_languages(config=cfg))
            if ocr_lang == "fas" and "fas" not in langs:
                return "", 0.0, "missing_fas_pack"
            lang = ocr_lang if (ocr_lang and ocr_lang in langs) else ("fas+eng" if "fas" in langs else "eng")
            data = pytesseract.image_to_data(pil_img, lang=lang, config=cfg, output_type=pytesseract.Output.DICT)
            words = [w for w in data.get("text", []) if str(w).strip()]
            confs = [float(c) for c in data.get("conf", []) if str(c).lstrip("-").isdigit() and float(c) >= 0]
            avg_conf = sum(confs) / len(confs) if confs else 0.0
            note = f"ocr_{lang}" + ("_no_fas_pack" if "fas" not in langs else "")
            return " ".join(words).strip(), round(avg_conf, 2), note
        except Exception as exc:
            return "", 0.0, f"ocr_unavailable:{exc}"

    def _ingest_docx(self, path: Path, workspace_id: str, doc_id: str) -> ExtractedDocument:
        import docx

        d = docx.Document(str(path))
        chunks: list[DocumentChunk] = []
        current_sec = "Introduction"
        buf: list[str] = []
        page_idx = 1

        for para in d.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.startswith("Heading"):
                if buf:
                    chunks.append(DocumentChunk(doc_id=doc_id, workspace_id=workspace_id, page_number=page_idx, section_name=current_sec, text="\n".join(buf)))
                    page_idx += 1
                    buf = []
                current_sec = txt
            else:
                buf.append(txt)

        tables: list[list[list[str]]] = []
        for tbl in d.tables:
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            tables.append(rows)

        if buf or tables or not chunks:
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    workspace_id=workspace_id,
                    page_number=page_idx,
                    section_name=current_sec,
                    text="\n".join(buf),
                    tables=tuple(tables),
                )
            )
        return ExtractedDocument(
            doc_id=doc_id,
            workspace_id=workspace_id,
            source_name=path.name,
            file_type="docx",
            page_count=len(chunks),
            chunks=chunks,
        )

    def _ingest_text(self, path: Path, workspace_id: str, doc_id: str, ftype: str) -> ExtractedDocument:
        raw = path.read_text(encoding="utf-8", errors="replace")
        sections = re.split(r"(?m)^(#{1,3}\s+.+)$", raw)
        chunks: list[DocumentChunk] = []
        if len(sections) <= 1:
            chunks.append(DocumentChunk(doc_id=doc_id, workspace_id=workspace_id, page_number=1, section_name="Body", text=raw.strip()))
        else:
            idx = 1
            cur_sec = "Overview"
            for part in sections:
                s = part.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    cur_sec = s.lstrip("#").strip()
                else:
                    chunks.append(DocumentChunk(doc_id=doc_id, workspace_id=workspace_id, page_number=idx, section_name=cur_sec, text=s))
                    idx += 1
        return ExtractedDocument(
            doc_id=doc_id,
            workspace_id=workspace_id,
            source_name=path.name,
            file_type=ftype,
            page_count=len(chunks),
            chunks=chunks,
        )

    def _detect_section(self, text: str, default: str) -> str:
        for line in text.splitlines():
            s = line.strip()
            if 3 <= len(s) <= 80:
                return s
        return default

    def answer_question(self, doc: ExtractedDocument, question: str, max_passages: int = 4) -> dict[str, Any]:
        stopwords = {
            "what", "is", "the", "a", "an", "of", "and", "or", "in", "on", "to", "for",
            "how", "when", "which", "are", "does", "do", "was", "were", "with", "that",
            "چه", "است", "در", "به", "از", "با", "که", "این", "آن", "چگونه", "کدام",
        }
        synonyms = {
            "encryption": {"encrypt", "encrypted", "aead", "chacha20poly1305", "x25519", "cipher", "رمزنگاری"},
            "encrypt": {"encryption", "aead", "chacha20poly1305", "x25519", "رمزنگاری"},
            "رمزنگاری": {"encryption", "encrypt", "aead", "chacha20poly1305", "x25519"},
            "limit": {"cap", "maximum", "max", "bytes", "سقف", "حداکثر"},
            "سقف": {"limit", "cap", "maximum", "max", "budget", "بودجه"},
            "budget": {"cost", "funding", "usd", "بودجه", "هزینه"},
            "بودجه": {"budget", "cost", "usd", "funding"},
            "timeout": {"deadline", "expire", "seconds", "مهلت"},
            "relay": {"relayed", "رله"},
        }
        raw_tokens = [t.lower() for t in re.findall(r"[\w\u0600-\u06FF]{2,}", question)]
        q_tokens = {t for t in raw_tokens if t not in stopwords} or set(raw_tokens)
        expanded = set(q_tokens)
        for t in q_tokens:
            expanded.update(synonyms.get(t, set()))

        candidates: list[tuple[float, DocumentChunk, str]] = []
        for ch in doc.chunks:
            sentences = re.split(r"(?<=[.!؟\n])\s+", ch.text)
            for sent in sentences:
                s_clean = sent.strip()
                if not s_clean:
                    continue
                s_tokens = {t.lower() for t in re.findall(r"[\w\u0600-\u06FF]{2,}", s_clean)}
                exact_hits = len(q_tokens & s_tokens)
                syn_hits = len((expanded - q_tokens) & s_tokens)
                stem_hits = sum(1 for qt in q_tokens if len(qt) >= 5 and any(st.startswith(qt[:5]) for st in s_tokens - q_tokens))
                score = exact_hits * 2.0 + syn_hits * 1.5 + stem_hits * 1.0
                if score >= 2.0:
                    candidates.append((score, ch, s_clean[:280]))

        if not candidates:
            return {
                "answered": False,
                "answer": "Insufficient evidence in authorized document.",
                "citations": [],
                "claims": [],
                "citations_verified": True,
                "conflict_detected": False,
                "ocr_uncertainty": doc.ocr_uncertainty,
            }

        # Relevance-first ranking (page diversity secondary)
        candidates.sort(key=lambda item: item[0], reverse=True)
        selected: list[tuple[DocumentChunk, str]] = []
        seen_exc: set[str] = set()
        for _, ch, exc in candidates:
            if exc not in seen_exc:
                selected.append((ch, exc))
                seen_exc.add(exc)
            if len(selected) >= max_passages:
                break

        citations: list[dict[str, Any]] = []
        claims: list[dict[str, Any]] = []
        synthesized_parts: list[str] = []
        all_verified = True
        unit_values: dict[str, set[str]] = {}
        for ch, exc in selected:
            resolved = exc in ch.text
            if not resolved:
                all_verified = False
            citations.append(
                {
                    "doc_id": ch.doc_id,
                    "page_number": ch.page_number,
                    "section_name": ch.section_name,
                    "excerpt": exc,
                    "resolved_to_source": resolved,
                    "ocr_used": ch.ocr_used,
                    "ocr_confidence": ch.ocr_confidence,
                }
            )
            claims.append(
                {
                    "claim": exc,
                    "page_number": ch.page_number,
                    "section_name": ch.section_name,
                    "excerpt": exc,
                    "supported": resolved,
                }
            )
            synthesized_parts.append(f"[p.{ch.page_number}] {exc}")
            for num, unit in re.findall(r"\b(\d+(?:\.\d+)?)\s*(bytes|usd|seconds|%|mb|gb)\b", exc.lower()):
                unit_values.setdefault(unit, set()).add(num)

        conflict_detected = any(len(vals) > 1 for vals in unit_values.values())
        return {
            "answered": True,
            "answer": " ".join(synthesized_parts),
            "citations": citations,
            "claims": claims,
            "citations_verified": all_verified,
            "conflict_detected": conflict_detected,
            "ocr_uncertainty": doc.ocr_uncertainty,
        }

    def summarize(self, doc: ExtractedDocument, start_page: int = 1, end_page: Optional[int] = None) -> dict[str, Any]:
        end = end_page or doc.page_count
        selected = [c for c in doc.chunks if start_page <= c.page_number <= end and c.text.strip()]
        bullets: list[dict[str, Any]] = []
        decisions: list[str] = []
        action_items: list[str] = []

        for c in selected:
            first_sent = re.split(r"(?<=[.!؟\n])\s+", c.text.strip())[0][:220]
            bullets.append({"page_number": c.page_number, "section_name": c.section_name, "summary": first_sent})
            for line in c.text.splitlines():
                low = line.lower()
                if any(k in low for k in ("decided", "decision", "approved", "تصمیم")):
                    decisions.append(f"[p.{c.page_number}] {line.strip()[:200]}")
                if any(k in low for k in ("action:", "todo:", "must ", "اقدام", "باید")):
                    action_items.append(f"[p.{c.page_number}] {line.strip()[:200]}")

        return {
            "doc_id": doc.doc_id,
            "pages_covered": [c.page_number for c in selected],
            "bullets": bullets,
            "decisions": decisions,
            "action_items": action_items,
            "ocr_uncertainty": doc.ocr_uncertainty,
        }

    def compare(self, doc_a: ExtractedDocument, doc_b: ExtractedDocument) -> dict[str, Any]:
        lines_a = [f"[p.{c.page_number} {c.section_name}] {c.text}" for c in doc_a.chunks]
        lines_b = [f"[p.{c.page_number} {c.section_name}] {c.text}" for c in doc_b.chunks]
        diff = list(difflib.unified_diff(lines_a, lines_b, fromfile=doc_a.source_name, tofile=doc_b.source_name, lineterm=""))
        return {
            "doc_a": doc_a.source_name,
            "doc_b": doc_b.source_name,
            "changed": bool(diff),
            "diff_lines": diff[:200],
        }

    def export_report(self, title: str, sections: list[tuple[str, str]], out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".docx":
            import docx

            d = docx.Document()
            d.add_heading(title, level=1)
            for heading, body in sections:
                d.add_heading(heading, level=2)
                d.add_paragraph(body)
            d.save(str(out_path))
            return out_path

        md = [f"# {title}\n"]
        for heading, body in sections:
            md.append(f"## {heading}\n\n{body}\n")
        out_path.write_text("\n".join(md), encoding="utf-8")
        return out_path
