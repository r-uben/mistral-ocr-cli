"""Configuration module for Mistral OCR."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

#: Valid values for ``--confidence-scores-granularity`` (OCR 4).
CONFIDENCE_GRANULARITIES = ("page", "block", "word")


@dataclass
class Config:
    """Configuration for Mistral OCR.

    The markdown body is owned by the canonical output contract: it is always
    clean (``## Page N`` headers, no ``# OCR Results`` block, no YAML
    frontmatter) and never copies the original input. The old
    ``save_original_images`` / ``include_metadata`` / ``include_page_headings``
    knobs are therefore gone; provenance lives only in the JSON sidecars.
    """

    api_key: str
    model: str = "mistral-ocr-latest"
    max_file_size_mb: int = 50
    include_images: bool = True
    table_format: str | None = None  # None, "markdown", or "html"
    extract_header: bool = False
    extract_footer: bool = False
    #: OCR 4: request per-page ``blocks[]`` (type, bbox, content, reading order).
    #: Off by default so existing callers get byte-identical output and an
    #: unchanged run fingerprint after upgrading. See ``_run_fingerprint``.
    include_blocks: bool = False
    #: OCR 4: ``page`` / ``block`` / ``word`` confidence scores. ``None`` = off.
    confidence_scores_granularity: str | None = None
    max_pages: int | None = None  # None = no limit
    max_workers: int = 1
    max_retries: int = 3
    retry_base_delay: float = 1.0
    quiet: bool = False
    verbose: bool = False

    @classmethod
    def from_env(cls, env_file: Path | None = None, api_key: str | None = None) -> "Config":
        """Load configuration from environment variables."""
        if env_file and env_file.exists():
            load_dotenv(env_file)
        else:
            load_dotenv()

        resolved_key = (
            api_key if api_key is not None else (os.getenv("MISTRAL_API_KEY") or "")
        ).strip()
        if not resolved_key:
            raise ValueError(
                "MISTRAL_API_KEY not found in environment variables. "
                "Please set it or create a .env file."
            )

        table_fmt = os.getenv("TABLE_FORMAT", "").lower() or None
        if table_fmt and table_fmt not in ("markdown", "html"):
            table_fmt = None

        granularity = os.getenv("CONFIDENCE_SCORES_GRANULARITY", "").lower() or None
        if granularity and granularity not in CONFIDENCE_GRANULARITIES:
            raise ValueError(
                f"CONFIDENCE_SCORES_GRANULARITY must be one of "
                f"{', '.join(sorted(CONFIDENCE_GRANULARITIES))}, got: {granularity!r}"
            )

        try:
            max_file_size_mb = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
        except ValueError as e:
            raise ValueError(
                f"MAX_FILE_SIZE_MB must be an integer, got: {os.getenv('MAX_FILE_SIZE_MB')!r}"
            ) from e
        if max_file_size_mb <= 0:
            raise ValueError(f"MAX_FILE_SIZE_MB must be positive, got: {max_file_size_mb}")

        try:
            max_retries = int(os.getenv("MAX_RETRIES", "3"))
        except ValueError as e:
            raise ValueError(
                f"MAX_RETRIES must be an integer, got: {os.getenv('MAX_RETRIES')!r}"
            ) from e
        if max_retries < 0:
            raise ValueError(f"MAX_RETRIES must be non-negative, got: {max_retries}")

        max_pages_str = os.getenv("MAX_PAGES", "")
        max_pages_val: int | None = None
        if max_pages_str:
            try:
                max_pages_val = int(max_pages_str)
            except ValueError as e:
                raise ValueError(f"MAX_PAGES must be an integer, got: {max_pages_str!r}") from e
            if max_pages_val <= 0:
                raise ValueError(f"MAX_PAGES must be positive, got: {max_pages_val}")

        try:
            retry_base_delay = float(os.getenv("RETRY_BASE_DELAY", "1.0"))
        except ValueError as e:
            raise ValueError(
                f"RETRY_BASE_DELAY must be a number, got: {os.getenv('RETRY_BASE_DELAY')!r}"
            ) from e
        if retry_base_delay < 0:
            raise ValueError(f"RETRY_BASE_DELAY must be non-negative, got: {retry_base_delay}")

        try:
            max_workers = max(1, int(os.getenv("MAX_WORKERS", "1")))
        except ValueError as e:
            raise ValueError(
                f"MAX_WORKERS must be an integer, got: {os.getenv('MAX_WORKERS')!r}"
            ) from e

        return cls(
            api_key=resolved_key,
            model=os.getenv("MISTRAL_MODEL", "mistral-ocr-latest"),
            max_file_size_mb=max_file_size_mb,
            include_images=os.getenv("INCLUDE_IMAGES", "true").lower() == "true",
            table_format=table_fmt,
            extract_header=os.getenv("EXTRACT_HEADER", "false").lower() == "true",
            extract_footer=os.getenv("EXTRACT_FOOTER", "false").lower() == "true",
            include_blocks=os.getenv("INCLUDE_BLOCKS", "false").lower() == "true",
            confidence_scores_granularity=granularity,
            max_pages=max_pages_val,
            max_workers=max_workers,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            verbose=os.getenv("VERBOSE", "false").lower() == "true",
        )

    def validate_file_size(self, file_path: Path) -> None:
        """Validate that file size is within limits."""
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.max_file_size_mb:
            raise ValueError(
                f"File size ({file_size_mb:.2f} MB) exceeds maximum allowed size "
                f"({self.max_file_size_mb} MB)"
            )
