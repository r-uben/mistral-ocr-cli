"""Tests for CLI flags (dry-run, quiet)."""

from unittest.mock import patch

import pytest
from click.testing import CliRunner
from ocr_output_contract import RunOutcome, Status

from mistral_ocr.cli import main


@pytest.fixture
def runner():
    return CliRunner()


def _make_env(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")


class TestDryRun:
    def test_dry_run_single_file(self, runner, tmp_path, monkeypatch):
        _make_env(monkeypatch)
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4 test")

        result = runner.invoke(main, [str(pdf), "--dry-run"])
        assert result.exit_code == 0
        assert "doc.pdf" in result.output
        assert "dry run" in result.output

    def test_dry_run_directory(self, runner, tmp_path, monkeypatch):
        _make_env(monkeypatch)
        (tmp_path / "a.pdf").write_bytes(b"%PDF")
        (tmp_path / "b.png").write_bytes(b"\x89PNG")
        (tmp_path / "c.txt").write_bytes(b"text")  # not supported

        result = runner.invoke(main, [str(tmp_path), "--dry-run"])
        assert result.exit_code == 0
        assert "a.pdf" in result.output
        assert "b.png" in result.output
        assert "c.txt" not in result.output
        assert "2 file(s) would be processed" in result.output

    def test_dry_run_empty_directory(self, runner, tmp_path, monkeypatch):
        _make_env(monkeypatch)
        result = runner.invoke(main, [str(tmp_path), "--dry-run"])
        assert result.exit_code == 0
        assert "No supported files" in result.output

    def test_dry_run_does_not_call_api(self, runner, tmp_path, monkeypatch):
        _make_env(monkeypatch)
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4 test")

        with patch("mistral_ocr.cli.OCRProcessor") as mock:
            result = runner.invoke(main, [str(pdf), "--dry-run"])
            assert result.exit_code == 0
            mock.assert_not_called()

    def test_dry_run_works_without_api_key(self, runner, tmp_path, monkeypatch):
        """Dry-run must not require MISTRAL_API_KEY."""
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4 test")

        result = runner.invoke(main, [str(pdf), "--dry-run"])
        assert result.exit_code == 0
        assert "doc.pdf" in result.output
        assert "dry run" in result.output

    def test_dry_run_directory_without_api_key(self, runner, tmp_path, monkeypatch):
        """Dry-run on a directory must not require MISTRAL_API_KEY."""
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
        (tmp_path / "a.pdf").write_bytes(b"%PDF")

        result = runner.invoke(main, [str(tmp_path), "--dry-run"])
        assert result.exit_code == 0
        assert "a.pdf" in result.output


class TestQuiet:
    def test_quiet_suppresses_output(self, runner, tmp_path, monkeypatch):
        _make_env(monkeypatch)
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4 test")

        with patch("mistral_ocr.cli.OCRProcessor") as mock_cls:
            mock_proc = mock_cls.return_value
            outcome = RunOutcome()
            outcome.add(Status.COMPLETED, output_path=str(tmp_path / "out.md"))
            mock_proc.process.return_value = outcome

            result = runner.invoke(main, [str(pdf), "--quiet"])
            assert result.exit_code == 0
            # Quiet mode: no banner, no completion message; only the output path.
            assert "Mistral OCR" not in result.output
            assert "Processing complete" not in result.output
            assert str(tmp_path / "out.md") in result.output

    def test_quiet_propagates_to_processor_console(self, runner, tmp_path, monkeypatch):
        """Quiet flag must set .quiet on the shared processor console."""
        _make_env(monkeypatch)
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4 test")

        with patch("mistral_ocr.cli.OCRProcessor") as mock_cls:
            mock_proc = mock_cls.return_value
            mock_proc.process.return_value = RunOutcome()

            runner.invoke(main, [str(pdf), "--quiet"])

            # The console imported from processor should be quiet
            from mistral_ocr.processor import console as proc_console

            assert proc_console.quiet is True

            # Reset for other tests
            proc_console.quiet = False

    def test_quiet_failure_not_on_stdout_goes_to_stderr(self, runner, tmp_path, monkeypatch):
        """Under --quiet a failed doc must NOT pollute the stdout path list.

        The stdout scripting contract is success .md paths only; per-file
        failures go to stderr. This drives the real processor (client mocked to
        fail) so the failed placeholder path is genuinely produced, then asserts
        it is absent from stdout and the failure is on stderr.
        """
        _make_env(monkeypatch)
        img = tmp_path / "broken.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")

        from types import SimpleNamespace

        def _fail_client(*_a, **_k):
            client = SimpleNamespace()
            client.ocr = SimpleNamespace(
                process=lambda **_kw: (_ for _ in ()).throw(RuntimeError("API down"))
            )
            client.files = SimpleNamespace(
                upload=lambda **_kw: SimpleNamespace(id="u1"),
                delete=lambda **_kw: None,
            )
            return client

        from mistral_ocr.processor import console as proc_console

        with patch("mistral_ocr.processor.Mistral", _fail_client):
            result = runner.invoke(
                main, [str(img), "--quiet", "-o", str(tmp_path / "out")], catch_exceptions=False
            )

        proc_console.quiet = False  # reset module-level state for other tests

        assert result.exit_code != 0
        # The failed placeholder .md path must NOT appear on stdout.
        assert "broken.md" not in result.stdout
        # The failure IS surfaced on stderr (SYS-02), even under --quiet.
        assert "broken.png" in result.stderr


class TestFleetParityAndStderr:
    def test_output_alias_flag(self, runner, tmp_path, monkeypatch):
        """--output works identically to -o / --output-dir."""
        _make_env(monkeypatch)
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4 test")
        out_dir = tmp_path / "custom_out"

        with patch("mistral_ocr.cli.OCRProcessor") as mock_cls:
            mock_proc = mock_cls.return_value
            mock_proc.process.return_value = RunOutcome()
            result = runner.invoke(main, [str(pdf), "--output", str(out_dir)])
            assert result.exit_code == 0
            assert mock_proc.process.call_args[0][1] == out_dir

    def test_quiet_missing_api_key_writes_to_stderr(self, runner, tmp_path, monkeypatch):
        """Missing API key error goes to stderr even when --quiet is set."""
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4 test")

        from mistral_ocr.processor import console as proc_console

        result = runner.invoke(main, [str(pdf), "--quiet"])
        proc_console.quiet = False
        assert result.exit_code == 1
        assert result.stdout.strip() == ""
        assert "MISTRAL_API_KEY" in result.stderr

    def test_socr_image_dir_stderr_last_line_and_no_key_leak(self, runner, tmp_path, monkeypatch):
        """Image-dir batch: structured HTTP status on stderr last line, never leaks API key."""
        secret = "sk-mistral-super-secret-xyz987"
        monkeypatch.setenv("MISTRAL_API_KEY", secret)
        monkeypatch.setenv("MAX_RETRIES", "0")

        images_dir = tmp_path / "images"
        images_dir.mkdir()
        (images_dir / "page_0001.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (images_dir / "page_0002.png").write_bytes(b"\x89PNG\r\n\x1a\n")

        from types import SimpleNamespace

        calls = {"n": 0}

        def _client(*_a, **_k):
            def _process(**_kw):
                calls["n"] += 1
                if calls["n"] == 2:
                    err = RuntimeError(
                        f"Request failed with Bearer {secret}\nrate limit exceeded for key {secret}"
                    )
                    err.status_code = 429
                    raise err
                return SimpleNamespace(pages=[SimpleNamespace(index=0, markdown="Page 1 text")])

            client = SimpleNamespace()
            client.ocr = SimpleNamespace(process=_process)
            client.files = SimpleNamespace(
                upload=lambda **_kw: SimpleNamespace(id="u1"),
                delete=lambda **_kw: None,
            )
            return client

        out_dir = tmp_path / "out"
        from mistral_ocr.processor import console as proc_console

        with patch("mistral_ocr.processor.Mistral", _client):
            result = runner.invoke(
                main,
                [
                    str(images_dir),
                    "-o",
                    str(out_dir),
                    "--model",
                    "mistral-ocr-latest",
                    "--no-images",
                    "-q",
                ],
            )
        proc_console.quiet = False

        assert result.exit_code == 1
        # Only succeeded page path on stdout.
        stdout_lines = [line for line in result.stdout.strip().splitlines() if line]
        assert stdout_lines == [str(out_dir / "page_0001_png" / "page_0001.md")]
        assert (out_dir / "page_0001_png" / "page_0001.md").exists()
        assert not (out_dir / "page_0002_png" / "page_0002.md").exists()

        # Structured actionable error on last line of stderr, no API key leak.
        assert secret not in result.stderr
        assert secret not in result.stdout
        last_err_line = result.stderr.strip().splitlines()[-1]
        assert "page_0002.png" in last_err_line
        assert "HTTP 429" in last_err_line
        assert "rate limit exceeded" in last_err_line
