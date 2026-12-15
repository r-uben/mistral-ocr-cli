"""Core OCR processing using the Mistral OCR API, emitting canonical output.

Mistral is a *cloud document-OCR API*: a file is uploaded once and the API
returns a per-page result list (each page carrying ``.markdown`` plus optional
OCR 3 fields — page dimensions, header/footer, tables, hyperlinks, embedded
images). This module owns *how OCR happens* (the API round-trip, large-PDF
chunking + global page re-indexing, and folding the per-page OCR 3 extras into
each page's markdown). The shared ``ocr-output-contract`` package owns *where
the bytes go and what the metadata looks like*, so mistral's output is
byte-structure-identical to every sibling engine.

The per-page text list this module produces is fed straight into the contract's
:func:`assemble_pages`, so every page of a document lands in ONE
``<root>/<rel/dir>/<stem>/<stem>.md`` under ``## Page N`` headers (the API's
whole-doc response is never dumped as a single blob). Embedded images are
normalised to PNG and named ``figures/figure_<N>_page<P>.png`` with resolving
links. Provenance lives only in the dual-level ``metadata.json`` sidecars — the
markdown body is clean (no ``# OCR Results`` header, no YAML frontmatter).

Audit fixes baked in here:

* **HIGH (idempotency)** — resume is now content-aware via the package's
  :meth:`RootIndex.is_completed` (status==completed AND SHA256 match), replacing
  the old resolved-path-equality skip that served stale output on in-place edits.
* **Metadata** — the non-standard ``files_processed``/``errors`` list schema is
  gone wholesale; the dual-level ``DocMetadata`` + ``RootIndex`` carries
  ``version``/``checksum``/``model``/``backend`` and records failures
  (``status=failed``).
* **Retry** — the catch-all that retried every ``SDKError`` (incl. permanent
  4xx) now excludes non-429 4xx, so auth/validation errors fail fast.
* **MAX_FILE_SIZE_MB** — now enforced for PDFs too, not only the non-PDF branch.
* **Exit policy** — a :class:`RunOutcome` drives a uniform nonzero exit on any
  failure, across single-file and batch.
"""

from __future__ import annotations

import io
import json
import logging
import re
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from mistralai.client import Mistral
from ocr_output_contract import (
    FIGURES_DIRNAME,
    DocMetadata,
    RootIndex,
    RunOutcome,
    Status,
    assemble_pages,
    doc_dir_for,
    failure_checksum,
    figure_filename,
    figure_markdown_link,
    figures_dir_for,
    markdown_path_for,
    relative_key,
    resolve_output_root,
    run_fingerprint,
    safe_checksum,
    sha256_checksum,
    utc_timestamp,
    write_doc_metadata,
)
from PIL import Image
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

from .config import Config
from .utils import (
    DOCUMENT_EXTENSIONS,
    create_data_uri,
    create_upright_image_data_uri,
    decode_base64_image,
    format_api_error,
    format_file_size,
    get_pdf_page_count,
    get_supported_files,
    prepare_upright_pdf,
    sanitize_error_message,
    split_pdf,
)

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

# Shared console instance — CLI sets .quiet on this directly
console = Console()

# Dedicated stderr console for per-file failures. It is NEVER muted by --quiet
# (the CLI only sets console.quiet), so SYS-02's "failures still emitted to
# stderr under --quiet" holds while stdout stays a clean one-path-per-line list
# of successful outputs for scripting. soft_wrap=True keeps each failure on one
# unbroken line so the last line of stderr always carries the actionable reason.
err_console = Console(stderr=True, soft_wrap=True)

#: Backend identifier recorded in metadata. Mistral is a cloud OCR API.
BACKEND = "mistral-api"

#: Sidecar carrying the OCR 4 ``blocks[]`` / confidence payload. Written beside
#: ``metadata.json``, never inside it (``DocMetadata`` is a closed field set)
#: and never inside ``figures/`` (the only directory conformance enumerates).
BLOCKS_FILENAME = "blocks.json"
BLOCKS_SIDECAR_VERSION = 1

# Mistral API limit: max pages per single OCR request
MAX_PAGES_PER_REQUEST = 1000

#: HTTP statuses that are transient and worth retrying. Everything else in the
#: 4xx range (401 auth, 400/422 validation, ...) is permanent and must fail fast.
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}

#: Exception class names in the MRO that represent transient transport/rate-limit
#: errors across both ``mistralai`` SDK types and ``httpx2``/``httpx`` without
#: coupling directly to the SDK's underlying HTTP library package name.
_TRANSIENT_EXCEPTION_NAMES = frozenset(
    {
        "RateLimitError",
        "InternalServerError",
        "ServiceUnavailableError",
        "TransportError",
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "NetworkError",
        "RemoteProtocolError",
        "ReadError",
        "WriteError",
        "CloseError",
    }
)

#: Matches a markdown inline image link ``![alt](target)``, capturing the alt
#: text and the raw target separately. Used to rewrite/strip the API's inline
#: image placeholders so the produced body never carries a dangling local link.
_INLINE_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _is_external_target(target: str) -> bool:
    """True for a target the conformance harness does not resolve on disk."""
    t = target.strip().lower()
    return t.startswith(("http://", "https://", "data:", "mailto:", "//", "#")) or t.startswith(
        "<http"
    )


def _rewrite_inline_image_link(markdown: str, image_id: str, target: str) -> tuple[str, bool]:
    """Rewrite an inline ``![..](image_id)`` placeholder to a canonical link.

    Replaces every inline image whose raw target equals ``image_id`` (the API's
    placeholder reference, e.g. ``img-0.jpeg``) with a link to the canonical
    figure file ``./figures/<target>``, preserving the original alt text. Returns
    ``(new_markdown, replaced)`` where ``replaced`` is True iff at least one
    placeholder matched. Matching is on the exact target token so unrelated
    image links are untouched.
    """
    if not image_id:
        return markdown, False
    replaced = False

    def _sub(match: re.Match[str]) -> str:
        nonlocal replaced
        alt, raw = match.group(1), match.group(2).strip()
        if raw == image_id:
            replaced = True
            label = alt or f"Figure (page {target})"
            return (
                f"![{alt}](./{FIGURES_DIRNAME}/{target})"
                if alt
                else f"![{label}](./{FIGURES_DIRNAME}/{target})"
            )
        return match.group(0)

    return _INLINE_IMAGE_RE.sub(_sub, markdown), replaced


def _strip_unresolved_image_links(markdown: str) -> str:
    """Drop any inline image link whose LOCAL target was never written.

    A figure that failed to save (Pillow could not decode/encode it) leaves the
    API's ``![..](img-N.jpeg)`` placeholder unrewritten. The conformance harness
    resolves every local inline link on disk, so such a dangling placeholder
    would FAIL conformance. We strip it (degrading to the alt text, or nothing)
    rather than ship a broken link. External targets (http/data/anchors) are
    left untouched.
    """

    def _sub(match: re.Match[str]) -> str:
        alt, raw = match.group(1), match.group(2).strip()
        # Already-canonical figure links and external targets are kept verbatim.
        if raw.startswith(f"./{FIGURES_DIRNAME}/") or raw.startswith(f"{FIGURES_DIRNAME}/"):
            return match.group(0)
        if _is_external_target(raw):
            return match.group(0)
        # A bare local target (e.g. img-0.jpeg) that survived rewriting points at
        # a figure that was never written: drop the link, keep any alt text.
        return alt

    return _INLINE_IMAGE_RE.sub(_sub, markdown)


@dataclass(frozen=True)
class _SavedFigure:
    """A figure that was written to disk, with the API id that referenced it.

    ``image_id`` is the API's original image reference (e.g. ``img-0.jpeg``) used
    to rewrite the matching inline placeholder; ``figure_number`` / ``page_number``
    give the canonical ``figure_<N>_page<P>.png`` identity.
    """

    image_id: str | None
    figure_number: int
    page_number: int


@dataclass
class OCRResult:
    """Result of OCR'ing one source document.

    ``pages`` holds the per-page markdown in order (already including any folded
    OCR 3 extras). ``page_images`` maps a 1-indexed page number to the list of
    ``(image_id, raw_bytes)`` pairs extracted from that page. The ``image_id`` is
    the API's reference for the image (e.g. ``img-0.jpeg``); it is what the page
    markdown's inline ``![img-0.jpeg](img-0.jpeg)`` placeholder points at, so we
    carry it through to rewrite that placeholder to the canonical figure filename
    (otherwise the body keeps a dangling local link that fails conformance).
    ``status`` maps to the contract enum: a document that could not be
    opened/processed at all is ``FAILED``; one whose API call returned zero pages
    is also ``FAILED``.
    """

    file_path: Path
    pages: list[str]
    page_images: dict[int, list[tuple[str | None, bytes]]] = field(default_factory=dict)
    processing_time: float = 0.0
    error: str | None = None
    #: Non-fatal note (e.g. ``--max-pages`` truncation), recorded in metadata.
    note: str | None = None
    #: OCR 4 ``blocks[]`` / confidence scores, keyed by the same 1-indexed page
    #: number used by the ``## Page N`` headers, so a consumer can join the
    #: sidecar to the body. Empty unless ``--include-blocks`` /
    #: ``--confidence-scores-granularity`` were requested. Never rendered into
    #: the markdown body — it is written to a ``blocks.json`` sidecar.
    page_blocks: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def status(self) -> Status:
        """``completed`` when the document yielded >=1 page; else ``failed``.

        The Mistral API does not surface per-page success/failure (it returns a
        page list or raises), so there is no ``partial`` state for a single doc:
        either the call produced pages (completed) or it did not (failed).
        """
        if self.pages and not self.error:
            return Status.COMPLETED
        return Status.FAILED


class OCRProcessor:
    """OCR processor using the Mistral AI API, routed through the contract."""

    def __init__(self, config: Config):
        """Initialize the OCR processor."""
        self.config = config
        try:
            self.client = Mistral(api_key=config.api_key)
        except (ValueError, TypeError, RuntimeError) as e:
            err_console.print(
                f"Failed to initialize Mistral client: "
                f"{sanitize_error_message(str(e), api_key=config.api_key)}"
            )
            raise
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # API round-trip (mistral-owned: how OCR happens)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        """Check if an error is transient and worth retrying.

        Fix (audit MEDIUM): a permanent 4xx ``SDKError`` (401 auth, 400/422
        validation) is NOT retried. Only the explicit transient statuses, the
        SDK's typed rate-limit/server errors, and network-level errors retry.
        An ``SDKError`` whose status we can read is gated on that status; one
        whose status we cannot read is treated as non-retryable (fail fast)
        rather than blindly retried.
        """
        # SDK-typed rate limit / server errors and httpx2/httpx transport errors
        if any(cls.__name__ in _TRANSIENT_EXCEPTION_NAMES for cls in type(error).__mro__):
            return True
        # SDK HTTP status errors: only the transient set retries.
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status is None:
            status = getattr(getattr(error, "raw_response", None), "status_code", None)
        if status is None:
            status = getattr(error, "status_code", None)
        if isinstance(status, int):
            return status in _RETRYABLE_STATUSES
        # Stdlib network-level transient errors retry; an SDKError with no readable
        # status is permanent (fail fast).
        return isinstance(error, (TimeoutError, ConnectionError, OSError))

    def _retry_op(self, fn: Callable[[], _T]) -> _T:
        """Execute ``fn`` with exponential backoff on transient errors."""
        max_attempts = self.config.max_retries + 1
        base_delay = self.config.retry_base_delay

        for attempt in range(max_attempts):
            try:
                return fn()
            except Exception as e:
                is_last = attempt == max_attempts - 1
                if is_last or not self._is_retryable(e):
                    raise
                delay = base_delay * (2**attempt)
                logger.warning(
                    "Retryable error (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    max_attempts,
                    sanitize_error_message(str(e), api_key=self.config.api_key),
                    delay,
                )
                time.sleep(delay)
        raise RuntimeError("Retry loop exited unexpectedly")

    def _call_with_retry(self, **ocr_kwargs: object) -> object:
        """Call ocr.process with exponential backoff on transient errors."""
        ocr_process: Any = self.client.ocr.process
        return self._retry_op(lambda: ocr_process(**ocr_kwargs))

    def _build_ocr_kwargs(self, document: dict[str, Any]) -> dict[str, Any]:
        """Build common OCR API kwargs."""
        ocr_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "document": document,
            "include_image_base64": self.config.include_images,
        }
        if self.config.table_format:
            ocr_kwargs["table_format"] = self.config.table_format
        if self.config.extract_header:
            ocr_kwargs["extract_header"] = True
        if self.config.extract_footer:
            ocr_kwargs["extract_footer"] = True
        if self.config.include_blocks:
            ocr_kwargs["include_blocks"] = True
        if self.config.confidence_scores_granularity:
            ocr_kwargs["confidence_scores_granularity"] = self.config.confidence_scores_granularity
        return ocr_kwargs

    def _upload_and_process(self, file_path: Path) -> object:
        """Upload a file via Mistral files API and process with OCR.

        The uploaded file is always deleted in a ``finally`` block so transient
        OCR files do not accumulate in the user's Mistral account/quota.
        """

        def _do_upload() -> Any:
            with open(file_path, "rb") as f:
                return self.client.files.upload(
                    file={"file_name": file_path.name, "content": f},
                    purpose="ocr",
                )

        uploaded = self._retry_op(_do_upload)
        try:
            document = {"type": "file", "file_id": uploaded.id}
            return self._call_with_retry(**self._build_ocr_kwargs(document))
        finally:
            try:
                self.client.files.delete(file_id=uploaded.id)
            except Exception:
                logger.debug("Failed to delete uploaded file %s", uploaded.id)

    def _process_pdf(self, file_path: Path) -> object:
        """Process a PDF, normalizing sideways pages upright and chunking if needed.

        Fix (audit LOW): the configured ``MAX_FILE_SIZE_MB`` is enforced here for
        PDFs too (the old code only validated the non-PDF branch).
        """
        self.config.validate_file_size(file_path)

        page_count = get_pdf_page_count(file_path)
        max_pages = self.config.max_pages
        effective_pages = min(page_count, max_pages) if max_pages else page_count

        with tempfile.TemporaryDirectory(prefix="mistral_upright_") as upright_tmp:
            upright_pdf = prepare_upright_pdf(file_path, Path(upright_tmp))

            if effective_pages <= MAX_PAGES_PER_REQUEST:
                if max_pages and page_count > max_pages:
                    logger.debug("Truncating %d-page PDF to %d pages", page_count, max_pages)
                    return self._process_pdf_chunked(upright_pdf, page_count)
                logger.debug("Uploading PDF directly (%d pages)", page_count)
                return self._upload_and_process(upright_pdf)

            logger.debug(
                "PDF has %d pages (processing %d), splitting into chunks of %d",
                page_count,
                effective_pages,
                MAX_PAGES_PER_REQUEST,
            )
            return self._process_pdf_chunked(upright_pdf, page_count)

    def _process_pdf_chunked(self, file_path: Path, total_pages: int) -> object:
        """Split a PDF into chunks, process each, and reassemble pages.

        Pages are re-indexed to their position in the original document and the
        original page objects are passed through to preserve all OCR 3 fields
        (tables, headers, footers, hyperlinks, dimensions).
        """
        from types import SimpleNamespace

        max_pages = self.config.max_pages

        with tempfile.TemporaryDirectory(prefix="mistral_ocr_") as tmp:
            chunks = split_pdf(
                file_path,
                Path(tmp),
                max_pages_per_chunk=MAX_PAGES_PER_REQUEST,
                max_pages=max_pages,
            )

            all_pages = []
            for chunk_path, start_page, chunk_count in chunks:
                logger.debug(
                    "Processing chunk: pages %d-%d", start_page + 1, start_page + chunk_count
                )
                response = self._upload_and_process(chunk_path)
                for local_idx, page in enumerate(getattr(response, "pages", [])):
                    page.index = start_page + local_idx
                    all_pages.append(page)

        result = SimpleNamespace(pages=all_pages)
        if max_pages and total_pages > max_pages:
            result.truncated = f"Processed {max_pages} of {total_pages} pages (--max-pages)"
        return result

    def _call_api(self, file_path: Path) -> object:
        """Run the Mistral OCR API on one file (PDF chunked, others via data URI)."""
        if not hasattr(self.client, "ocr"):
            raise AttributeError(
                "OCR endpoint not available in Mistral client. "
                "Please ensure you have the latest mistralai package "
                "and OCR access enabled for your API key."
            )
        logger.debug("Sending to Mistral OCR API (model=%s)...", self.config.model)

        if file_path.suffix.lower() == ".pdf":
            return self._process_pdf(file_path)

        # Images and other documents: validate size, use data URI.
        self.config.validate_file_size(file_path)
        if file_path.suffix.lower() in DOCUMENT_EXTENSIONS:
            document = {"type": "document_url", "document_url": create_data_uri(file_path)}
        else:
            document = {
                "type": "image_url",
                "image_url": create_upright_image_data_uri(file_path),
            }
        return self._call_with_retry(**self._build_ocr_kwargs(document))

    # ------------------------------------------------------------------
    # Page parsing: API page list -> per-page markdown + figure bytes
    # ------------------------------------------------------------------

    def _render_page_markdown(self, page: Any) -> str:
        """Fold one API page's OCR 3 extras into a single markdown body.

        The contract supplies the ``## Page N`` header at assembly time, so this
        produces only the page *body*: optional page dimensions, header/footer
        quotes, the OCR text, the structured tables, and hyperlinks. The API's
        inline image placeholders (``![img-0.jpeg](img-0.jpeg)``) are kept here
        verbatim and later rewritten to canonical figure links / stripped by
        :meth:`_render_page_with_figures` once figures are saved, so the produced
        body never carries a dangling local image link.

        Tables: when ``--table-format=markdown|html`` is set, Mistral OCR returns
        tables in the structured ``page.tables`` field, NOT inline in
        ``page.markdown`` (the markdown may carry a placeholder referencing the
        table ``id``). Each structured table is rendered into the body so the
        ``--table-format`` flag is not a silent no-op: a placeholder is replaced
        in place when present, otherwise the table is appended.
        """
        parts: list[str] = []

        dims = getattr(page, "dimensions", None)
        if dims:
            w = getattr(dims, "width", None)
            h = getattr(dims, "height", None)
            if w and h:
                parts.append(f"*Page size: {w} x {h}*")

        header = getattr(page, "header", None)
        if header:
            parts.append(f"> **Header:** {header}")

        markdown = getattr(page, "markdown", None) or ""
        markdown, appended_tables = self._render_tables(markdown, getattr(page, "tables", None))
        if markdown:
            parts.append(markdown)
        if appended_tables:
            parts.append(appended_tables)

        hyperlinks = getattr(page, "hyperlinks", None)
        if hyperlinks:
            lines = ["**Hyperlinks:**"]
            for link in hyperlinks:
                if isinstance(link, str):
                    url = link.strip()
                    if url:
                        lines.append(f"- [{url}]({url})")
                else:
                    text = getattr(link, "text", "") or ""
                    url = getattr(link, "url", "") or getattr(link, "href", "") or ""
                    if url:
                        lines.append(f"- [{text or url}]({url})")
            if len(lines) > 1:
                parts.append("\n".join(lines))

        footer = getattr(page, "footer", None)
        if footer:
            parts.append(f"> **Footer:** {footer}")

        return "\n\n".join(parts).strip()

    @staticmethod
    def _render_one_table(table: Any) -> str:
        """Render one structured OCR-3 table object into markdown body text.

        ``content`` already carries the table in the requested ``--table-format``
        (a markdown table or an HTML ``<table>``); HTML is passed through verbatim
        (markdown renderers accept inline HTML), markdown likewise. Empty content
        renders to an empty string.
        """
        content: str = str(getattr(table, "content", "") or "")
        return content.strip()

    @classmethod
    def _render_tables(cls, markdown: str, tables: Any) -> tuple[str, str]:
        """Fold structured ``page.tables`` into the page body.

        Returns ``(markdown, appended)`` where ``markdown`` has any in-body table
        placeholder (a markdown link/text referencing the table ``id``) replaced
        by the rendered table, and ``appended`` is the concatenation of tables
        that had no placeholder to anchor them (so a populated ``tables`` field is
        never silently discarded). When ``--table-format`` is NOT set the API
        inlines tables in ``page.markdown`` and ``tables`` is empty, so this is a
        no-op and the existing inline content is preserved.
        """
        if not tables:
            return markdown, ""

        appended: list[str] = []
        for table in tables:
            rendered = cls._render_one_table(table)
            if not rendered:
                continue
            table_id = getattr(table, "id", None)
            placeholder = cls._table_placeholder(markdown, table_id)
            if placeholder is not None:
                markdown = markdown.replace(placeholder, rendered)
            else:
                appended.append(rendered)
        return markdown, "\n\n".join(appended)

    @staticmethod
    def _table_placeholder(markdown: str, table_id: Any) -> str | None:
        """Return the exact placeholder substring in ``markdown`` for a table id.

        Mistral may embed a table placeholder such as ``[tbl-0.html](tbl-0.html)``
        or a bare ``tbl-0.html`` token referencing the table ``id``. Returns the
        matched substring to replace, or ``None`` if no placeholder is present.
        """
        if not table_id or not markdown:
            return None
        tid = str(table_id)
        linked = f"[{tid}]({tid})"
        if linked in markdown:
            return linked
        if tid in markdown:
            return tid
        return None

    @staticmethod
    def _page_image_bytes(page: Any) -> list[tuple[str | None, bytes]]:
        """Decode the embedded base64 images on one API page into raw bytes.

        Returns ``(image_id, raw_bytes)`` pairs, preserving the API's image id
        (e.g. ``img-0.jpeg``) so the page markdown's inline placeholder pointing
        at that id can later be rewritten to the canonical figure filename.
        """
        out: list[tuple[str | None, bytes]] = []
        for image in getattr(page, "images", None) or []:
            b64 = getattr(image, "image_base64", None) or getattr(image, "base64", None)
            if not b64:
                continue
            image_id = getattr(image, "id", None)
            try:
                out.append(
                    (str(image_id) if image_id is not None else None, decode_base64_image(b64))
                )
            except Exception as exc:
                logger.warning("Failed to decode embedded image: %s", exc)
        return out

    @staticmethod
    def _jsonable(value: Any) -> Any:
        """Recursively convert an SDK object to JSON-safe primitives.

        Pydantic models are dumped via ``model_dump``; any ``*base64*`` key is
        dropped wholesale. An OCR 4 ``image`` block can carry the same embedded
        payload the figures pipeline already writes to disk, and the API's image
        ids are chunk-local (``img-0.jpeg`` restarts in every chunk of a split
        PDF), so keeping either would bloat the sidecar with bytes that resolve
        to nothing. Bbox / type / content survive; the pixels do not.
        """
        if hasattr(value, "model_dump"):
            value = value.model_dump()
        if isinstance(value, dict):
            return {
                k: OCRProcessor._jsonable(v) for k, v in value.items() if "base64" not in k.lower()
            }
        if isinstance(value, (list, tuple)):
            return [OCRProcessor._jsonable(v) for v in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def _page_block_payload(self, page: Any) -> dict[str, Any]:
        """Extract the OCR 4 blocks / confidence payload for one page.

        Returns an empty dict when the page carries neither, so a response from
        a model that ignored the flags produces no sidecar rather than a file
        full of nulls.
        """
        payload: dict[str, Any] = {}
        if self.config.include_blocks:
            blocks = getattr(page, "blocks", None)
            if blocks:
                payload["blocks"] = self._jsonable(blocks)
        if self.config.confidence_scores_granularity:
            scores = getattr(page, "confidence_scores", None)
            if scores:
                payload["confidence_scores"] = self._jsonable(scores)
        return payload

    def _parse_response(self, file_path: Path, response: Any, start: float) -> OCRResult:
        """Turn an API response into an OCRResult (per-page text + figure bytes)."""
        pages_obj = getattr(response, "pages", None) or []
        pages: list[str] = []
        page_images: dict[int, list[tuple[str | None, bytes]]] = {}
        page_blocks: dict[int, dict[str, Any]] = {}
        finish_reason = getattr(response, "finish_reason", None)
        for page in pages_obj:
            page_no = getattr(page, "index", len(pages)) + 1
            if not finish_reason:
                finish_reason = getattr(page, "finish_reason", None)
            pages.append(self._render_page_markdown(page))
            if self.config.include_images:
                imgs = self._page_image_bytes(page)
                if imgs:
                    page_images[page_no] = imgs
            payload = self._page_block_payload(page)
            if payload:
                page_blocks[page_no] = payload
        note = getattr(response, "truncated", None) if hasattr(response, "truncated") else None
        if pages and all(not p.strip() for p in pages) and not page_images and not page_blocks:
            pages = []
        error: str | None = None
        if not pages:
            error = "Empty response from Mistral OCR (no pages returned)"
            if finish_reason:
                error = f"{error} finish_reason={finish_reason}"
        return OCRResult(
            file_path=file_path,
            pages=pages,
            page_images=page_images,
            processing_time=time.time() - start,
            error=error,
            note=note,
            page_blocks=page_blocks,
        )

    def process_file(self, file_path: Path) -> OCRResult:
        """OCR a single file into an OCRResult (no output written)."""
        start = time.time()
        try:
            response = self._call_api(file_path)
            return self._parse_response(file_path, response, start)
        except Exception as e:
            formatted = format_api_error(e, api_key=self.config.api_key)
            logger.error("Error processing %s: %s", file_path.name, formatted)
            logger.debug("Traceback for %s", file_path.name, exc_info=True)
            return OCRResult(
                file_path=file_path,
                pages=[],
                processing_time=time.time() - start,
                error=formatted,
            )

    # ------------------------------------------------------------------
    # Output writing (all routed through the ocr-output-contract package)
    # ------------------------------------------------------------------

    def save_results(self, result: OCRResult, output_root: Path, rel_key: str) -> Path:
        """Write the aggregated markdown + figures for one document.

        Layout is owned entirely by the contract:
        ``<output_root>/<rel/dir>/<stem>/<stem>.md`` plus a ``figures/`` folder.
        Figures are normalised to PNG, named ``figure_<N>_page<P>.png``, and
        linked from the page that produced them. The body is clean (no
        ``# OCR Results`` header, no frontmatter).

        Failed documents never write a placeholder ``.md`` file (e.g.
        ``*[OCR Failed]*``); any stale ``.md`` or ``blocks.json`` from an earlier
        run is removed, and the failure is recorded in ``metadata.json``.
        """
        doc_dir = doc_dir_for(output_root, rel_key)
        doc_dir.mkdir(parents=True, exist_ok=True)
        markdown_path = Path(markdown_path_for(doc_dir, rel_key))

        if result.status is not Status.COMPLETED:
            markdown_path.unlink(missing_ok=True)
            (doc_dir / BLOCKS_FILENAME).unlink(missing_ok=True)
            return markdown_path

        page_figures = self._save_figures(result, doc_dir)
        pages = [
            self._render_page_with_figures(text, page_figures.get(idx, []))
            for idx, text in enumerate(result.pages, start=1)
        ]
        body = assemble_pages(pages)
        if result.note:
            body = f"> **Note:** {result.note}\n\n" + body

        markdown_path.write_text(body, encoding="utf-8")
        self._write_blocks_sidecar(result, doc_dir)
        if self.config.verbose:
            console.print(f"[green]Saved:[/green] {markdown_path}")
        return markdown_path

    def _write_blocks_sidecar(self, result: OCRResult, doc_dir: Path) -> None:
        """Write (or remove) the ``blocks.json`` sidecar for one document.

        The sidecar lives beside ``metadata.json`` rather than inside it:
        ``DocMetadata`` is a closed field set, and the conformance harness only
        enumerates ``figures/``, so an extra top-level file is contract-safe
        while an extra metadata field or an extra file under ``figures/`` is not.

        Page keys are the same 1-indexed numbers as the body's ``## Page N``
        headers (globally re-indexed for chunked PDFs), so a consumer can join
        the two. Nothing here is ever rendered into the markdown body.

        A re-run with blocks turned off deletes any sidecar left by an earlier
        run: otherwise the doc dir would carry blocks from one fingerprint next
        to metadata from another, silently claiming to describe this run.
        """
        sidecar = doc_dir / BLOCKS_FILENAME
        if not result.page_blocks:
            sidecar.unlink(missing_ok=True)
            return
        payload = {
            "version": BLOCKS_SIDECAR_VERSION,
            "backend": BACKEND,
            "model": self.config.model,
            "pages": [
                {"page": page_no, **result.page_blocks[page_no]}
                for page_no in sorted(result.page_blocks)
            ],
        }
        sidecar.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _render_page_with_figures(text: str, figures: list[_SavedFigure]) -> str:
        """Resolve a page's figures into its markdown body.

        For each saved figure, the API's inline placeholder ``![..](image_id)``
        is rewritten IN PLACE to the canonical ``./figures/figure_<N>_page<P>.png``
        link, so no dangling local image link survives (the conformance harness
        resolves every inline link on disk; an unrewritten ``img-0.jpeg`` link
        would point at a file that was never written and FAIL conformance). A
        figure whose id is NOT referenced inline (the engine extracted an image
        the model did not place in the markdown) is appended at the end so it is
        still surfaced with a resolving link rather than silently dropped.

        Finally, any inline image link still pointing at a bare LOCAL target
        (e.g. a placeholder whose figure failed to save, or one the API emitted
        with no extractable image bytes) is stripped, so the body can never carry
        a dangling local image link regardless of what the API returned.
        """
        for fig in figures:
            link = figure_markdown_link(fig.figure_number, fig.page_number)
            target = figure_filename(fig.figure_number, fig.page_number)
            replaced = False
            if fig.image_id:
                text, replaced = _rewrite_inline_image_link(text, fig.image_id, target)
            if not replaced:
                text = f"{text}\n\n{link}" if text else link
        return _strip_unresolved_image_links(text)

    def _save_figures(self, result: OCRResult, doc_dir: Path) -> dict[int, list[_SavedFigure]]:
        """Persist extracted images as PNG; return per-page saved-figure records.

        Figures are numbered globally (``figure_1``, ``figure_2``, ...) across the
        whole document and tagged with their source page, matching the canonical
        ``figure_<N>_page<P>.png`` naming. Each returned record carries the API's
        original ``image_id`` so the page renderer can rewrite the matching inline
        placeholder. A figure that fails to save is simply not recorded, so its
        inline placeholder is left for the renderer to strip (never a dangling
        local link in the produced body).
        """
        if not (result.page_images and self.config.include_images):
            return {}

        figures_dir = figures_dir_for(doc_dir)
        figures_dir.mkdir(parents=True, exist_ok=True)
        saved: dict[int, list[_SavedFigure]] = {}
        figure_counter = 0
        for page_no in sorted(result.page_images):
            for image_id, raw in result.page_images[page_no]:
                figure_counter += 1
                filename = figure_filename(figure_counter, page_no)
                img_path = figures_dir / filename
                try:
                    image: Image.Image = Image.open(io.BytesIO(raw))
                    if image.mode not in ("RGB", "RGBA"):
                        image = image.convert("RGB")
                    image.save(img_path, format="PNG")
                    saved.setdefault(page_no, []).append(
                        _SavedFigure(
                            image_id=image_id,
                            figure_number=figure_counter,
                            page_number=page_no,
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to save figure %d (page %d): %s", figure_counter, page_no, exc
                    )
                    figure_counter -= 1
        return saved

    def _run_fingerprint(self) -> str:
        """Fingerprint of the run config that affects *what output is produced*.

        Beyond model + backend, mistral's OCR-3 toggles change the produced
        markdown, so they are passed to the contract's ``run_fingerprint`` via the
        ``extra`` dict (the v0.1.2 channel for engine-specific output-affecting
        flags) rather than being string-mangled into ``task``: the resolved table
        format, header / footer extraction, and embedded-image extraction. A
        re-run under a different ``--table-format`` / ``--extract-headers`` /
        ``--extract-footers`` / ``--no-images`` / ``--model`` therefore
        reprocesses instead of silently reusing a cached result keyed only on the
        input checksum. ``extra`` carries the RESOLVED effective values (including
        falsy ones), so ``True``/``False`` stay distinct and key order is
        irrelevant.

        The OCR 4 keys are the one deliberate exception: they are added ONLY when
        enabled. ``run_fingerprint`` hashes the whole ``extra`` dict, so emitting
        ``include_blocks: False`` would change every fingerprint the moment this
        feature shipped, invalidating every previously completed document and
        forcing a full re-OCR of existing corpora at OCR 4 pricing ($4/1k pages)
        — for a flag the user never turned on. Omitting them at their defaults
        keeps an untouched run byte- and fingerprint-identical to one made before
        this feature existed, while still forcing a re-OCR when a flag is
        actually toggled (adding or removing the key changes the hash).
        """
        extra = {
            "table_format": self.config.table_format or None,
            "extract_header": bool(self.config.extract_header),
            "extract_footer": bool(self.config.extract_footer),
            "include_images": bool(self.config.include_images),
        }
        if self.config.include_blocks:
            extra["include_blocks"] = True
        if self.config.confidence_scores_granularity:
            extra["confidence_scores_granularity"] = self.config.confidence_scores_granularity
        fingerprint: str = run_fingerprint(model=self.config.model, backend=BACKEND, extra=extra)
        return fingerprint

    def _build_doc_metadata(
        self, result: OCRResult, markdown_path: Path, output_root: Path
    ) -> DocMetadata:
        """Assemble the per-document metadata record from a result."""
        status = result.status
        if status is Status.COMPLETED:
            checksum = sha256_checksum(result.file_path)
            output_path = str(markdown_path.relative_to(output_root))
            error = None
        else:
            checksum = failure_checksum(result.file_path)
            output_path = ""
            error = (
                sanitize_error_message(result.error, api_key=self.config.api_key)
                if result.error
                else None
            )
        return DocMetadata(
            status=status,
            checksum=checksum,
            model=self.config.model,
            backend=BACKEND,
            processing_time=result.processing_time,
            timestamp=utc_timestamp(),
            output_path=output_path,
            pages=result.page_count,
            error=error,
            fingerprint=self._run_fingerprint(),
        )

    def _persist(
        self, result: OCRResult, output_root: Path, rel_key: str, index: RootIndex
    ) -> tuple[DocMetadata, Path]:
        """Write markdown, figures, and BOTH metadata levels for one document.

        Always writes output (markdown + per-doc + root metadata) regardless of
        OCR success, so failures are recorded with ``status=failed`` per the canon.

        Persistence is also failure-isolated: if a save / metadata-write / index
        record raises (e.g. a disk-full / permission / OSError), the exception is
        NOT allowed to escape and abort the whole batch. Instead it is folded into
        a ``status=failed`` record (best-effort persisted, both metadata levels),
        and a failed :class:`DocMetadata` is returned so the caller marks this one
        document failed and the batch continues — uniform per-file failure
        accounting that covers I/O failures during persistence, not just OCR.
        """
        markdown_path = markdown_path_for(doc_dir_for(output_root, rel_key), rel_key)
        try:
            markdown_path = self.save_results(result, output_root, rel_key)
            meta = self._build_doc_metadata(result, markdown_path, output_root)
            doc_dir = doc_dir_for(output_root, rel_key)
            write_doc_metadata(doc_dir, rel_key, meta)
            with self._lock:
                index.record(rel_key, meta)
            return meta, markdown_path
        except Exception as exc:
            sanitized = sanitize_error_message(str(exc), api_key=self.config.api_key)
            logger.error("Failed to persist output for %s: %s", rel_key, sanitized)
            logger.debug("Persistence traceback for %s", rel_key, exc_info=True)
            failed_meta = self._build_failed_persist_metadata(
                result, markdown_path, output_root, sanitized
            )
            self._best_effort_record_failure(output_root, rel_key, index, failed_meta)
            return failed_meta, markdown_path

    def _build_failed_persist_metadata(
        self, result: OCRResult, markdown_path: Path, output_root: Path, exc_msg: str
    ) -> DocMetadata:
        """Build a ``status=failed`` record for a persistence I/O failure."""
        checksum = failure_checksum(result.file_path)
        return DocMetadata(
            status=Status.FAILED,
            checksum=checksum,
            model=self.config.model,
            backend=BACKEND,
            processing_time=result.processing_time,
            timestamp=utc_timestamp(),
            output_path="",
            pages=result.page_count,
            error=f"persistence failed: {exc_msg}",
            fingerprint=self._run_fingerprint(),
        )

    def _best_effort_record_failure(
        self, output_root: Path, rel_key: str, index: RootIndex, meta: DocMetadata
    ) -> None:
        """Try to persist a failed record without ever re-raising.

        The original persistence already failed, so these writes may also fail;
        each is isolated so the batch still continues and the in-memory
        :class:`RunOutcome` (driven by the returned meta) remains authoritative
        even when nothing reaches disk.
        """
        try:
            write_doc_metadata(doc_dir_for(output_root, rel_key), rel_key, meta)
        except Exception:
            logger.debug("Best-effort per-doc failure write also failed for %s", rel_key)
        try:
            with self._lock:
                index.record(rel_key, meta)
        except Exception:
            logger.debug("Best-effort root-index failure write also failed for %s", rel_key)

    def _record_unreadable_input(
        self, file_path: Path, output_root: Path, rel_key: str, index: RootIndex
    ) -> DocMetadata:
        """Record a ``status=failed`` entry for an input unreadable at pre-check.

        Discovery can yield a file that is unreadable by the time the idempotency
        pre-check hashes it (permission denied, deleted/replaced mid-run, a broken
        symlink that passed discovery). Using the contract's ``safe_checksum`` the
        ``OSError`` no longer propagates and aborts the whole run (the SYS-02 "one
        bad file aborts the batch" failure mode); instead it is folded into a
        durable per-file failure and the batch CONTINUES.
        """
        meta = DocMetadata(
            status=Status.FAILED,
            # failure_checksum yields a valid ``sha256:`` value -- the real digest
            # if the file is now readable, else the canonical UNREADABLE_CHECKSUM
            # sentinel -- never the old bare ``"sha256:"`` (no digest). The schema
            # requires a ``sha256:`` checksum even on a failure record, and the
            # sentinel can never equal a real digest, so a later readable run
            # reprocesses instead of treating it as already done.
            checksum=failure_checksum(file_path),
            model=self.config.model,
            backend=BACKEND,
            processing_time=0.0,
            timestamp=utc_timestamp(),
            output_path="",
            pages=0,
            error=f"input unreadable at idempotency pre-check: {file_path}",
            fingerprint=self._run_fingerprint(),
        )
        self._best_effort_record_failure(output_root, rel_key, index, meta)
        return meta

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def process(
        self,
        input_path: Path,
        output_path: Path | None = None,
        reprocess: bool = False,
    ) -> RunOutcome:
        """Process an input path (file or directory). Returns a RunOutcome.

        Output goes to ``resolve_output_root(input_path, output_path)`` — default
        ``<input-parent>/ocr/``; ``-o`` overrides; never required. The returned
        :class:`RunOutcome` carries the uniform exit policy: nonzero if any file
        failed, across both single-file and batch runs.
        """
        if input_path.is_file():
            return self._process_single_file(input_path, output_path, reprocess)
        if input_path.is_dir():
            return self._process_directory(input_path, output_path, reprocess)
        raise ValueError(f"Input path does not exist: {input_path}")

    def _process_single_file(
        self, file_path: Path, output_path: Path | None, reprocess: bool
    ) -> RunOutcome:
        """Process a single file. Scan root is the file's parent (rel key = name)."""
        outcome = RunOutcome()
        output_root = resolve_output_root(file_path, output_path)
        output_root.mkdir(parents=True, exist_ok=True)
        rel_key = relative_key(file_path, file_path.parent)
        index = RootIndex(output_root)

        # SYS-02: an input unreadable at the pre-check (permission denied, deleted
        # mid-run, broken symlink) must be recorded status=failed and NOT abort —
        # safe_checksum returns None instead of raising OSError.
        checksum = safe_checksum(file_path)
        if checksum is None:
            meta = self._record_unreadable_input(file_path, output_root, rel_key, index)
            outcome.add(meta.status, detail=rel_key)
            with self._lock:
                err_console.print(f"FAILED {rel_key}: {meta.error}")
            return outcome

        # Fix (audit HIGH): content-aware skip — status==completed AND checksum
        # match AND output still on disk AND a matching run fingerprint (model /
        # OCR-3 toggles) — so an in-place edit, a deleted output, or a config
        # change all force reprocessing instead of serving stale output.
        if not reprocess and index.is_completed(
            rel_key, checksum, fingerprint=self._run_fingerprint()
        ):
            console.print(f"[yellow]Already processed:[/yellow] {file_path.name}")
            console.print("[dim]Use --reprocess to force reprocessing[/dim]")
            # Emit the existing .md path so the quiet scripting contract still
            # reports a path for skipped-but-valid docs (one .md path per line).
            doc_dir = doc_dir_for(output_root, rel_key)
            outcome.add(Status.COMPLETED, output_path=str(markdown_path_for(doc_dir, rel_key)))
            return outcome

        console.print(f"[blue]Processing:[/blue] {file_path}")
        console.print(f"[blue]Output:[/blue] {output_root}\n")

        with self._progress() as progress:
            if progress is not None:
                progress.add_task(f"OCR {file_path.name}", total=None)
            result = self.process_file(file_path)

        meta, markdown_path = self._persist(result, output_root, rel_key, index)
        # Only successful outputs land in outcome.outputs (the quiet stdout
        # scripting list). A failed doc's placeholder .md path is NOT echoed to
        # stdout as if it succeeded; the failure goes to stderr instead.
        if meta.status is Status.COMPLETED:
            outcome.add(Status.COMPLETED, output_path=str(markdown_path))
            console.print("\n[green]Success[/green]")
            console.print(f"[dim]Time: {result.processing_time:.2f}s[/dim]")
        else:
            outcome.add(meta.status, detail=rel_key)
            console.print(f"\n[red]Failed:[/red] {meta.error}")
            with self._lock:
                err_console.print(f"FAILED {rel_key}: {meta.error}")
        return outcome

    def _process_directory(
        self, dir_path: Path, output_path: Path | None, reprocess: bool
    ) -> RunOutcome:
        """Process all supported files in a directory, keyed on input-rel paths."""
        outcome = RunOutcome()
        output_root = resolve_output_root(dir_path, output_path)

        # Discovery (contract iter_input_files) excludes the resolved output root
        # so prior outputs are never re-ingested; it does NOT skip arbitrary dirs
        # merely named 'ocr'.
        files = get_supported_files(dir_path, output_root)
        if not files:
            console.print("[yellow]No supported files found in the directory.[/yellow]")
            return outcome

        output_root.mkdir(parents=True, exist_ok=True)
        index = RootIndex(output_root)

        files_to_process: list[tuple[Path, str]] = []
        for f in files:
            rel_key = relative_key(f, dir_path)
            # SYS-02: an input unreadable at the pre-check is recorded failed and
            # the batch CONTINUES — safe_checksum returns None instead of raising
            # an OSError that would abort the whole directory run.
            checksum = safe_checksum(f)
            if checksum is None:
                meta = self._record_unreadable_input(f, output_root, rel_key, index)
                outcome.add(meta.status, detail=rel_key)
                with self._lock:
                    err_console.print(f"FAILED {rel_key}: {meta.error}")
                continue
            if not reprocess and index.is_completed(
                rel_key, checksum, fingerprint=self._run_fingerprint()
            ):
                if self.config.verbose:
                    console.print(f"[dim]Skipping: {rel_key}[/dim]")
                # Emit the existing .md path so quiet scripting still reports a
                # path for skipped-but-valid docs.
                doc_dir = doc_dir_for(output_root, rel_key)
                outcome.add(Status.COMPLETED, output_path=str(markdown_path_for(doc_dir, rel_key)))
            else:
                files_to_process.append((f, rel_key))

        if not files_to_process:
            if outcome.has_failures:
                console.print("[yellow]No files left to process (some inputs failed).[/yellow]")
            else:
                console.print("[green]All files already processed.[/green]")
                console.print("[dim]Use --reprocess to force reprocessing.[/dim]")
            return outcome

        workers = self.config.max_workers
        console.print(f"[blue]Processing {len(files_to_process)} file(s)...[/blue]")
        if workers > 1:
            console.print(f"[blue]Using {workers} concurrent workers[/blue]")
        console.print(f"[blue]Output:[/blue] {output_root}\n")

        start_time = time.time()
        with self._progress(total=len(files_to_process)) as progress:
            task = (
                progress.add_task("Processing files...", total=len(files_to_process))
                if progress is not None
                else None
            )

            if workers <= 1:
                for file_path, rel_key in files_to_process:
                    if progress is not None and task is not None:
                        size = format_file_size(file_path.stat().st_size)
                        progress.update(task, description=f"Processing {rel_key} ({size})...")
                    result = self.process_file(file_path)
                    self._record(result, output_root, rel_key, index, outcome)
                    if progress is not None and task is not None:
                        progress.update(task, advance=1)
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = {
                        executor.submit(self.process_file, fp): (fp, rk)
                        for fp, rk in files_to_process
                    }
                    for future in as_completed(futures):
                        _fp, rel_key = futures[future]
                        result = future.result()
                        self._record(result, output_root, rel_key, index, outcome)
                        if progress is not None and task is not None:
                            progress.update(task, advance=1)

        total = outcome.completed + outcome.failed + outcome.partial
        console.print(f"\n[green]Completed:[/green] {outcome.completed}/{total} files")
        if outcome.has_failures:
            console.print(f"[red]Failures:[/red] {outcome.failed} failed")
        console.print(f"[dim]Total time: {time.time() - start_time:.2f}s[/dim]")
        return outcome

    def _record(
        self,
        result: OCRResult,
        output_root: Path,
        rel_key: str,
        index: RootIndex,
        outcome: RunOutcome,
    ) -> None:
        """Persist one result and fold its status into the run outcome.

        Only successful docs contribute their .md path to ``outcome.outputs`` (the
        quiet stdout scripting list); failures are routed to stderr instead, so a
        scripting consumer never mistakes a failed placeholder for a success.
        """
        meta, markdown_path = self._persist(result, output_root, rel_key, index)
        if meta.status is Status.COMPLETED:
            outcome.add(Status.COMPLETED, output_path=str(markdown_path))
            console.print(f"  [green]OK[/green] {rel_key} ({result.processing_time:.1f}s)")
        else:
            outcome.add(meta.status, detail=rel_key)
            console.print(f"  [red]FAILED[/red] {rel_key}: {meta.error}")
            with self._lock:
                err_console.print(f"FAILED {rel_key}: {meta.error}")

    def _progress(self, total: int | None = None) -> Progress | _NullProgress:
        """A rich Progress, or a no-op context when quiet."""
        if self.config.quiet:
            return _NullProgress()
        return Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
            console=console,
            transient=True,
        )


class _NullProgress:
    """A context manager standing in for rich.Progress under --quiet."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None
