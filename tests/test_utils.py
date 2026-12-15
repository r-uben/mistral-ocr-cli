"""Tests for utility functions (mistral-specific I/O only).

Output-shape helpers (output-root resolution, keying, layout, metadata, figure
naming) now live in the ``ocr-output-contract`` package and are exercised via
``test_output_contract.py``, not here.
"""

import base64

import pytest

from mistral_ocr.utils import (
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    create_data_uri,
    create_upright_image_data_uri,
    decode_base64_image,
    dominant_text_direction,
    encode_file_to_base64,
    format_api_error,
    format_file_size,
    get_mime_type,
    get_supported_files,
    prepare_upright_pdf,
    sanitize_error_message,
    upright_rotation_degrees,
    upright_rotation_for,
)


class TestExtensionSets:
    def test_supported_is_union(self):
        assert SUPPORTED_EXTENSIONS == DOCUMENT_EXTENSIONS | IMAGE_EXTENSIONS
        assert ".pdf" in DOCUMENT_EXTENSIONS
        assert ".png" in IMAGE_EXTENSIONS


class TestEncodeFileToBase64:
    def test_encodes_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_bytes(b"hello")
        result = encode_file_to_base64(f)
        assert base64.b64decode(result) == b"hello"


class TestGetMimeType:
    @pytest.mark.parametrize(
        "suffix,expected",
        [
            (".pdf", "application/pdf"),
            (".jpg", "image/jpeg"),
            (".jpeg", "image/jpeg"),
            (".png", "image/png"),
            (".webp", "image/webp"),
            (".tif", "image/tiff"),
            (".docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ],
    )
    def test_known_types(self, suffix, expected, tmp_path):
        f = tmp_path / f"file{suffix}"
        f.write_bytes(b"")
        assert get_mime_type(f) == expected

    def test_unsupported_raises(self, tmp_path):
        f = tmp_path / "file.qqq_unknown_ext"
        f.write_bytes(b"")
        with pytest.raises(ValueError, match="Unsupported file type"):
            get_mime_type(f)


class TestCreateDataUri:
    def test_creates_uri(self, tmp_path):
        f = tmp_path / "test.png"
        f.write_bytes(b"\x89PNG")
        uri = create_data_uri(f)
        assert uri.startswith("data:image/png;base64,")


class TestDecodeBase64Image:
    def test_decodes_raw(self):
        raw = base64.b64encode(b"pixels").decode()
        assert decode_base64_image(raw) == b"pixels"

    def test_strips_data_uri_prefix(self):
        raw = base64.b64encode(b"pixels").decode()
        uri = f"data:image/png;base64,{raw}"
        assert decode_base64_image(uri) == b"pixels"


class TestGetSupportedFiles:
    def test_finds_supported_files(self, tmp_path):
        (tmp_path / "doc.pdf").write_bytes(b"")
        (tmp_path / "img.png").write_bytes(b"")
        (tmp_path / "notes.txt").write_bytes(b"")
        files = get_supported_files(tmp_path, tmp_path / "ocr")
        names = {f.name for f in files}
        assert names == {"doc.pdf", "img.png"}

    def test_excludes_resolved_output_root(self, tmp_path):
        """The RESOLVED output root (its prior outputs) is excluded on a rerun."""
        out = tmp_path / "ocr"
        out.mkdir()
        (out / "result.pdf").write_bytes(b"")
        (tmp_path / "input.pdf").write_bytes(b"")
        files = get_supported_files(tmp_path, out)
        assert len(files) == 1
        assert files[0].name == "input.pdf"

    def test_does_not_exclude_arbitrary_dir_named_ocr(self, tmp_path):
        """A non-output dir literally named 'ocr' is NOT skipped (the bug fix).

        Under the user's own .../toolkits/ocr/... tree the old name-based
        exclusion silently dropped every input. Only the resolved output root is
        excluded now, so an input under an 'ocr'-named ancestor is processed.
        """
        ocr_dir = tmp_path / "ocr"
        ocr_dir.mkdir()
        (ocr_dir / "report.pdf").write_bytes(b"")
        # Output root is elsewhere, so the 'ocr' input dir must survive.
        files = get_supported_files(tmp_path, tmp_path / "results")
        assert {f.name for f in files} == {"report.pdf"}

    def test_excludes_custom_output_root_inside_input(self, tmp_path):
        """A custom -o dir nested in the input tree is excluded by resolved path."""
        sub = tmp_path / "output"
        sub.mkdir()
        (sub / "file.pdf").write_bytes(b"")
        (tmp_path / "input.pdf").write_bytes(b"")
        files = get_supported_files(tmp_path, sub)
        assert {f.name for f in files} == {"input.pdf"}

    def test_recursive(self, tmp_path):
        sub = tmp_path / "nested"
        sub.mkdir()
        (sub / "deep.jpg").write_bytes(b"")
        files = get_supported_files(tmp_path, tmp_path / "ocr")
        assert len(files) == 1
        assert files[0].name == "deep.jpg"


class TestFormatFileSize:
    @pytest.mark.parametrize(
        "size,expected",
        [
            (500, "500.00 B"),
            (1024, "1.00 KB"),
            (1024 * 1024, "1.00 MB"),
            (1024 * 1024 * 1024, "1.00 GB"),
        ],
    )
    def test_formatting(self, size, expected):
        assert format_file_size(size) == expected


class TestUprightRotation:
    @pytest.mark.parametrize(
        "direction,expected_deg",
        [
            ((1.0, 0.0), 0),
            ((0.0, -1.0), 90),
            ((-1.0, 0.0), 180),
            ((0.0, 1.0), 270),
            ((0.0, 0.0), 0),
        ],
    )
    def test_upright_rotation_degrees(self, direction, expected_deg):
        assert upright_rotation_degrees(direction) == expected_deg

    def test_dominant_text_direction(self):
        blocks = [
            {"lines": [{"dir": (0.0, -1.0)}, {"dir": (0.0, -1.0)}]},
            {"lines": [{"dir": (1.0, 0.0)}]},
        ]
        assert dominant_text_direction(blocks) == (0.0, -1.0)
        assert dominant_text_direction([]) == (1.0, 0.0)

    def test_upright_rotation_for_fail_open(self):
        class BrokenPage:
            def get_text(self, *_a, **_k):
                raise RuntimeError("bad page")

        assert upright_rotation_for(BrokenPage()) == 0

    def test_prepare_upright_pdf_rotates_sideways_page(self, tmp_path):
        import pymupdf

        src = tmp_path / "sideways.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=600)
        # Insert vertical text rotated 90 degrees so dir == (0, -1)
        page.insert_text((200, 400), "Sideways table header", rotate=90)
        doc.save(str(src))
        doc.close()

        with pymupdf.open(str(src)) as check_doc:
            assert upright_rotation_for(check_doc[0]) == 90

        out_dir = tmp_path / "upright"
        prepared = prepare_upright_pdf(src, out_dir)
        assert prepared != src
        assert prepared.exists()
        with pymupdf.open(str(prepared)) as rotated_doc:
            assert rotated_doc[0].rotation == 90
            assert rotated_doc[0].rect.width > rotated_doc[0].rect.height
            assert upright_rotation_for(rotated_doc[0]) == 0

    def test_prepare_upright_pdf_preserves_image_only_rotation(self, tmp_path):
        import io

        import pymupdf
        from PIL import Image

        src = tmp_path / "scanned_rot90.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=600)
        buf = io.BytesIO()
        Image.new("RGB", (40, 60), color="white").save(buf, format="PNG")
        page.insert_image(page.rect, stream=buf.getvalue())
        page.set_rotation(90)
        doc.save(str(src))
        doc.close()

        # No text lines -> must not reset existing /Rotate 90
        assert prepare_upright_pdf(src, tmp_path / "upright") == src

    def test_prepare_upright_pdf_leaves_upright_untouched(self, tmp_path):
        import pymupdf

        src = tmp_path / "normal.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=600)
        page.insert_text((50, 100), "Normal horizontal text")
        doc.save(str(src))
        doc.close()

        prepared = prepare_upright_pdf(src, tmp_path / "upright")
        assert prepared == src

    def test_create_upright_image_data_uri_applies_exif_orientation(self, tmp_path):
        from PIL import Image

        src = tmp_path / "rotated.jpg"
        img = Image.new("RGB", (20, 10), color="red")
        exif = img.getexif()
        exif[274] = 6  # 90 CW -> transposed dimensions should become (10, 20)
        img.save(src, format="JPEG", exif=exif.tobytes())

        uri = create_upright_image_data_uri(src)
        assert uri.startswith("data:image/png;base64,")
        raw = decode_base64_image(uri)
        import io

        with Image.open(io.BytesIO(raw)) as out_img:
            assert out_img.size == (10, 20)


class TestErrorSanitization:
    def test_sanitize_redacts_secrets_and_collapses_newlines(self):
        raw = "Failed\nAuthorization: Bearer tok_abc123\napi_key=mysecretkey\nline2"
        cleaned = sanitize_error_message(raw, api_key="mysecretkey")
        assert "\n" not in cleaned
        assert "tok_abc123" not in cleaned
        assert "mysecretkey" not in cleaned
        assert "[REDACTED]" in cleaned

    def test_format_api_error_includes_status_and_finish_reason(self):
        err = RuntimeError("token my-secret-key failed")
        err.status_code = 429
        err.finish_reason = "length"
        err.body = '{"message": "Rate limit exceeded for my-secret-key"}'
        msg = format_api_error(err, api_key="my-secret-key")
        assert msg.startswith("HTTP 429:")
        assert "Rate limit exceeded" in msg
        assert "finish_reason=length" in msg
        assert "my-secret-key" not in msg
