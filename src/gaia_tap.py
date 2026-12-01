"""ESA Gaia TAP sync/async ADQL client with hard concurrency cap and SHA-256 logging."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import threading
import time
from typing import Iterable, Sequence
import xml.etree.ElementTree as ET

import requests


ESA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap"
ARI_MIRROR_TAP_URL = "https://gaia.ari.uni-heidelberg.de/tap"
MAX_CONCURRENT_JOBS = 3
ESA_QUEUE_LIMIT = 50
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 2.0


class TapClientError(RuntimeError):
    """Base error raised for Gaia TAP failures."""


class TapServiceUnavailableError(TapClientError):
    """Raised when the TAP endpoint returns maintenance HTML or 5xx status."""


class TapQueryError(TapClientError):
    """Raised when the TAP server rejects or fails an ADQL query."""


@dataclass(frozen=True)
class TapQuerySpec:
    """Named ADQL query definition for throttled execution."""

    name: str
    adql: str
    output_format: str = "csv"


@dataclass(frozen=True)
class TapQueryReceipt:
    """Cryptographically verifiable receipt for a downloaded TAP result."""

    query_name: str
    tap_url: str
    mode: str
    output_format: str
    adql: str
    output_path: str
    sha256: str
    byte_size: int
    row_count: int | None
    fetched_utc: str
    job_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_concurrency(max_workers: int) -> int:
    """Enforce the pre-registered <=3 concurrent TAP job limit."""
    if not isinstance(max_workers, int) or isinstance(max_workers, bool):
        raise ValueError(f"max_workers must be an integer, got {type(max_workers).__name__}")
    if max_workers < 1 or max_workers > MAX_CONCURRENT_JOBS:
        raise ValueError(
            f"max_workers={max_workers} violates hard Gaia TAP cap (1..{MAX_CONCURRENT_JOBS})"
        )
    return max_workers


def sha256_bytes(payload: bytes) -> str:
    """Return hex SHA-256 digest of raw payload bytes."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _detect_html_maintenance(response: requests.Response) -> bool:
    content_type = response.headers.get("content-type", "").lower()
    prefix = response.content[:512].lstrip().lower()
    return "text/html" in content_type or prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html")


def _extract_votable_error(payload: bytes) -> str | None:
    prefix = payload[:512].lstrip()
    if not (prefix.startswith(b"<?xml") or prefix.startswith(b"<VOTABLE")):
        return None
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return None
    for elem in root.iter():
        if elem.tag.endswith("INFO") and elem.attrib.get("name") == "QUERY_STATUS":
            if elem.attrib.get("value", "").upper() == "ERROR":
                return (elem.text or "TAP VOTABLE QUERY_STATUS=ERROR").strip()
    return None


def _count_csv_rows(payload: bytes) -> int:
    text = payload.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = sum(1 for _ in reader)
    return max(0, rows - 1)


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(path)


class GaiaTapClient:
    """Throttled ESA/partner Gaia TAP client supporting sync and async ADQL jobs."""

    def __init__(
        self,
        tap_url: str = ESA_TAP_URL,
        max_workers: int = MAX_CONCURRENT_JOBS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        session: requests.Session | None = None,
    ) -> None:
        self.tap_url = tap_url.rstrip("/")
        self.max_workers = validate_concurrency(max_workers)
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.timeout_seconds = timeout_seconds
        self._semaphore = threading.Semaphore(self.max_workers)
        self._session = session or requests.Session()
        self._session.headers.setdefault("User-Agent", "gaia-dr4-hvs-hunt/0.1 (pre-registered)")

    def _request_with_retry(self, method: str, url: str, **kwargs: object) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.request(
                    method,
                    url,
                    timeout=self.timeout_seconds,
                    **kwargs,
                )
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise TapServiceUnavailableError(f"TAP transport error for {url}: {exc}") from exc

            if response.status_code in (429, 500, 502, 503, 504):
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                    continue
                raise TapServiceUnavailableError(
                    f"TAP HTTP {response.status_code} at {url}: {response.text[:300]}"
                )

            if _detect_html_maintenance(response):
                raise TapServiceUnavailableError(
                    f"TAP endpoint {url} returned HTML (likely pre-release maintenance)"
                )

            if response.status_code >= 400:
                votable_err = _extract_votable_error(response.content)
                detail = votable_err or response.text[:400]
                raise TapQueryError(f"TAP HTTP {response.status_code} at {url}: {detail}")

            return response

        raise TapServiceUnavailableError(f"TAP request exhausted retries for {url}: {last_exc}")

    def query_sync(
        self,
        adql: str,
        output_path: Path,
        query_name: str = "sync_query",
        output_format: str = "csv",
    ) -> TapQueryReceipt:
        """Execute a synchronous ADQL query and persist bytes with SHA-256 receipt."""
        endpoint = f"{self.tap_url}/sync"
        payload_params = {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": output_format,
            "QUERY": adql,
        }
        with self._semaphore:
            response = self._request_with_retry("POST", endpoint, data=payload_params)

        votable_err = _extract_votable_error(response.content)
        if votable_err is not None:
            raise TapQueryError(f"ADQL error in {query_name}: {votable_err}")

        raw_bytes = response.content
        _write_atomic(output_path, raw_bytes)
        row_count = _count_csv_rows(raw_bytes) if output_format.lower() == "csv" else None
        return TapQueryReceipt(
            query_name=query_name,
            tap_url=self.tap_url,
            mode="sync",
            output_format=output_format,
            adql=adql,
            output_path=str(output_path),
            sha256=sha256_bytes(raw_bytes),
            byte_size=len(raw_bytes),
            row_count=row_count,
            fetched_utc=datetime.now(timezone.utc).isoformat(),
            job_id=None,
        )

    def query_async(
        self,
        adql: str,
        output_path: Path,
        query_name: str = "async_query",
        output_format: str = "csv",
        poll_interval_seconds: float = 2.0,
        max_wait_seconds: float = 600.0,
    ) -> TapQueryReceipt:
        """Submit an asynchronous UWS TAP job, poll until completion, and save with SHA-256."""
        async_endpoint = f"{self.tap_url}/async"
        submit_data = {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": output_format,
            "PHASE": "RUN",
            "QUERY": adql,
        }
        with self._semaphore:
            submit_resp = self._request_with_retry(
                "POST",
                async_endpoint,
                data=submit_data,
                allow_redirects=False,
            )
            job_url = submit_resp.headers.get("Location")
            if not job_url:
                raise TapQueryError(
                    f"Async TAP submission for {query_name} missing Location header"
                )
            job_url = job_url.rstrip("/")
            job_id = job_url.rsplit("/", 1)[-1]

            deadline = time.monotonic() + max_wait_seconds
            phase = "PENDING"
            while time.monotonic() < deadline:
                phase_resp = self._request_with_retry("GET", f"{job_url}/phase")
                phase = phase_resp.text.strip().upper()
                if phase == "COMPLETED":
                    break
                if phase in ("ERROR", "ABORTED"):
                    err_resp = self._request_with_retry("GET", f"{job_url}/error")
                    raise TapQueryError(
                        f"Async TAP job {job_id} ({query_name}) ended in {phase}: {err_resp.text[:400]}"
                    )
                time.sleep(poll_interval_seconds)

            if phase != "COMPLETED":
                raise TapQueryError(
                    f"Async TAP job {job_id} ({query_name}) timed out after {max_wait_seconds}s in {phase}"
                )

            result_resp = self._request_with_retry("GET", f"{job_url}/results/result")
            raw_bytes = result_resp.content

        _write_atomic(output_path, raw_bytes)
        row_count = _count_csv_rows(raw_bytes) if output_format.lower() == "csv" else None
        return TapQueryReceipt(
            query_name=query_name,
            tap_url=self.tap_url,
            mode="async",
            output_format=output_format,
            adql=adql,
            output_path=str(output_path),
            sha256=sha256_bytes(raw_bytes),
            byte_size=len(raw_bytes),
            row_count=row_count,
            fetched_utc=datetime.now(timezone.utc).isoformat(),
            job_id=job_id,
        )

    def run_batch(
        self,
        queries: Sequence[TapQuerySpec],
        output_dir: Path,
        async_mode: bool = False,
        max_workers: int | None = None,
    ) -> list[TapQueryReceipt]:
        """Execute a batch of ADQL queries under the <=3 concurrent job guard."""
        workers = validate_concurrency(max_workers if max_workers is not None else self.max_workers)
        if len(queries) > ESA_QUEUE_LIMIT:
            raise ValueError(
                f"Batch size {len(queries)} exceeds ESA queue limit of {ESA_QUEUE_LIMIT}"
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        receipts_by_name: dict[str, TapQueryReceipt] = {}

        def _execute(spec: TapQuerySpec) -> TapQueryReceipt:
            ext = "csv" if spec.output_format.lower() == "csv" else "vot"
            out_path = output_dir / f"{spec.name}.{ext}"
            if async_mode:
                return self.query_async(
                    spec.adql,
                    out_path,
                    query_name=spec.name,
                    output_format=spec.output_format,
                )
            return self.query_sync(
                spec.adql,
                out_path,
                query_name=spec.name,
                output_format=spec.output_format,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_execute, spec): spec for spec in queries}
            for future in as_completed(futures):
                receipt = future.result()
                receipts_by_name[receipt.query_name] = receipt

        return [receipts_by_name[spec.name] for spec in queries]

    def verify_table_columns(
        self,
        table_name: str,
        required_columns: Iterable[str],
        cache_dir: Path,
    ) -> tuple[bool, list[str], TapQueryReceipt]:
        """Check tap_schema.columns to confirm every required column exists before sweeping."""
        adql = (
            "SELECT column_name FROM tap_schema.columns "
            f"WHERE table_name = '{table_name}' ORDER BY column_name"
        )
        safe_name = f"schema_{table_name.replace('.', '_')}"
        receipt = self.query_sync(
            adql,
            cache_dir / f"{safe_name}.csv",
            query_name=safe_name,
            output_format="csv",
        )
        present: set[str] = set()
        with Path(receipt.output_path).open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                col = (row.get("column_name") or "").strip().strip('"')
                if col:
                    present.add(col)
        missing = sorted(set(required_columns) - present)
        return len(missing) == 0, missing, receipt


def write_checksum_manifest(receipts: Sequence[TapQueryReceipt], manifest_path: Path) -> None:
    """Persist a JSON manifest recording every TAP query and its SHA-256 digest."""
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "receipt_count": len(receipts),
        "receipts": [r.to_dict() for r in receipts],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
