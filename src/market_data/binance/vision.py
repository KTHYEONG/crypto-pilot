import http.client
import io
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import cast
from xml.etree import ElementTree

import pandas as pd

_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_DOWNLOAD_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True, slots=True)
class BucketObject:
    key: str
    etag: str
    size: int


def _child_text(element: ElementTree.Element, tag: str) -> str:
    node = element.find(tag)
    return (node.text or "").strip() if node is not None else ""


def _is_truncated(root: ElementTree.Element) -> bool:
    node = root.find(f".//{_S3_NS}IsTruncated")
    return node is not None and (node.text or "").strip().lower() == "true"


class BinanceVisionDownloader:
    """Utility for collecting historical statistical data from Binance Vision (data.binance.vision)."""

    BASE_URL = "https://data.binance.vision/data/futures/um"
    S3_LISTING_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
    DEFAULT_TIMEOUT_SECONDS = 20
    # Vision archive requests are globally paced below the configured RPM ceiling.
    # Four in-flight requests hide archive latency without increasing the request rate.
    DEFAULT_MAX_CONCURRENCY = 4
    DEFAULT_MAX_WEIGHT_PER_MIN = 600
    DEFAULT_BACKOFF_BASE_SECONDS = 1.0
    DEFAULT_BACKOFF_MAX_SECONDS = 30.0
    DEFAULT_MAX_RETRIES = 4

    def __init__(self) -> None:
        """Initializes Binance Vision downloader."""
        self.logger = logging.getLogger("BinanceVision")
        self.max_concurrency = self._env_int(
            "BINANCE_VISION_MAX_CONCURRENCY",
            default=self.DEFAULT_MAX_CONCURRENCY,
            min_value=1,
        )
        self.max_weight_per_min = self._env_int(
            "BINANCE_VISION_MAX_WEIGHT_PER_MIN",
            default=self.DEFAULT_MAX_WEIGHT_PER_MIN,
            min_value=1,
        )
        self.backoff_base_seconds = self._env_float(
            "BINANCE_VISION_BACKOFF_BASE_SECONDS",
            default=self.DEFAULT_BACKOFF_BASE_SECONDS,
            min_value=0.1,
        )
        self.backoff_max_seconds = self._env_float(
            "BINANCE_VISION_BACKOFF_MAX_SECONDS",
            default=self.DEFAULT_BACKOFF_MAX_SECONDS,
            min_value=self.backoff_base_seconds,
        )
        self.max_retries = self._env_int(
            "BINANCE_VISION_MAX_RETRIES",
            default=self.DEFAULT_MAX_RETRIES,
            min_value=0,
        )
        default_interval_seconds = (60.0 / float(self.max_weight_per_min)) * 1.2
        self.min_request_interval_seconds = self._env_float(
            "BINANCE_VISION_MIN_REQUEST_INTERVAL_SECONDS",
            default=default_interval_seconds,
            min_value=0.01,
        )
        self._request_semaphore = threading.BoundedSemaphore(self.max_concurrency)
        self._request_lock = threading.Lock()
        self._next_request_monotonic = 0.0

    @staticmethod
    def _env_int(name: str, default: int, min_value: int) -> int:
        value = os.getenv(name)
        if value is None:
            return default
        try:
            return max(min_value, int(value))
        except ValueError:
            return default

    @staticmethod
    def _env_float(name: str, default: float, min_value: float) -> float:
        value = os.getenv(name)
        if value is None:
            return default
        try:
            return max(min_value, float(value))
        except ValueError:
            return default

    def _wait_for_turn(self) -> None:
        """Ensures global minimum request interval."""
        with self._request_lock:
            now = time.monotonic()
            wait_seconds = max(0.0, self._next_request_monotonic - now)
            if wait_seconds > 0:
                time.sleep(wait_seconds)
                now = time.monotonic()
            self._next_request_monotonic = now + self.min_request_interval_seconds

    @staticmethod
    def _is_retryable_http_error(error: urllib.error.HTTPError) -> bool:
        return error.code == 429 or 500 <= error.code <= 599

    def _parse_retry_after_seconds(self, raw: str | None) -> float | None:
        if not raw:
            return None
        try:
            return max(0.0, float(raw.strip()))
        except ValueError:
            pass
        try:
            retry_at = parsedate_to_datetime(raw.strip())
            now = datetime.now(tz=retry_at.tzinfo)
            return max(0.0, (retry_at - now).total_seconds())
        except Exception:
            return None

    def _compute_backoff_seconds(
        self,
        attempt: int,
        http_error: urllib.error.HTTPError | None = None,
    ) -> float:
        base: float = min(self.backoff_max_seconds, self.backoff_base_seconds * (2**attempt))
        retry_after_seconds: float | None = None
        if http_error is not None:
            retry_after_seconds = self._parse_retry_after_seconds(
                http_error.headers.get("Retry-After"),
            )
        if retry_after_seconds is not None:
            bounded = min(self.backoff_max_seconds, max(base, retry_after_seconds))
            return float(bounded)
        return base

    def _read_url_bytes(self, url: str, timeout: int | None = None) -> bytes:
        timeout_seconds = timeout or self.DEFAULT_TIMEOUT_SECONDS
        for attempt in range(self.max_retries + 1):
            try:
                with self._request_semaphore:
                    self._wait_for_turn()
                    with urllib.request.urlopen(  # noqa: S310
                        url,
                        timeout=timeout_seconds,
                    ) as response:
                        return cast(bytes, response.read())
            except urllib.error.HTTPError as http_error:
                if not self._is_retryable_http_error(http_error) or attempt >= self.max_retries:
                    raise
                backoff = self._compute_backoff_seconds(attempt, http_error=http_error)
                self.logger.warning(
                    "Retryable HTTP error %s for %s (attempt %s/%s), backoff %.2fs",
                    http_error.code,
                    url,
                    attempt + 1,
                    self.max_retries + 1,
                    backoff,
                )
                time.sleep(backoff)
            except (urllib.error.URLError, TimeoutError, OSError) as err:
                if attempt >= self.max_retries:
                    raise
                backoff = self._compute_backoff_seconds(attempt)
                self.logger.warning(
                    "Network error fetching %s (attempt %s/%s): %s; backoff %.2fs",
                    url,
                    attempt + 1,
                    self.max_retries + 1,
                    err,
                    backoff,
                )
                time.sleep(backoff)
        raise RuntimeError("Unreachable retry loop for _read_url_bytes")

    def _fetch_zip_csv(self, url: str) -> pd.DataFrame:
        zip_data = self._read_url_bytes(url)
        with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
            csv_names = [name for name in zf.namelist() if name.endswith(".csv")]
            if not csv_names:
                return pd.DataFrame()
            with zf.open(csv_names[0]) as handle:
                df = pd.read_csv(handle, header=None)
                if not df.empty:
                    # Some archives (e.g. fundingRate) carry a header row.
                    first_val = str(df.iloc[0, 0]).lower()
                    if first_val in ("calc_time", "create_time", "timestamp", "open_time"):
                        df = df.iloc[1:].reset_index(drop=True)
                return df

    def _vision_path_url(self, *parts: str) -> str:
        encoded = "/".join(urllib.parse.quote(p.strip("/")) for p in parts if p)
        return f"{self.BASE_URL}/{encoded}"

    def _fetch_zip_by_path(self, *parts: str) -> pd.DataFrame:
        url = self._vision_path_url(*parts)
        try:
            return self._fetch_zip_csv(url)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                self.logger.debug("Vision data not found (404): %s", url)
                return pd.DataFrame()
            self.logger.warning("HTTP error fetching Vision zip (%s): %s", url, e)
            return pd.DataFrame()
        except Exception as e:
            self.logger.warning("Unexpected error fetching Vision zip (%s): %s", url, e)
            return pd.DataFrame()

    def fetch_klines_archive_monthly(
        self,
        symbol: str,
        interval: str,
        year: int,
        month: int,
    ) -> pd.DataFrame:
        """Downloads monthly klines archive ZIP and returns it as DataFrame."""
        month_str = f"{month:02d}"
        filename = f"{symbol}-{interval}-{year}-{month_str}.zip"
        return self._fetch_zip_by_path("monthly", "klines", symbol, interval, filename)

    def fetch_funding_rate_monthly(self, symbol: str, year: int, month: int) -> pd.DataFrame:
        """Downloads monthly fundingRate archive ZIP and returns it as DataFrame."""
        month_str = f"{month:02d}"
        filename = f"{symbol}-fundingRate-{year}-{month_str}.zip"
        return self._fetch_zip_by_path("monthly", "fundingRate", symbol, filename)

    def fetch_archive_bytes(self, *parts: str) -> bytes | None:
        """Fetch raw archive bytes for ``BASE_URL/<parts>``."""
        url = self._vision_path_url(*parts)
        try:
            return self._read_url_bytes(url)
        except urllib.error.HTTPError as http_error:
            if http_error.code == 404:
                return None
            raise

    def list_object_keys(self, *, prefix: str, timeout: int | None = None) -> list[str] | None:
        """List all object keys, returning None on listing failure."""
        ns = _S3_NS
        try:
            keys = [
                (node.text or "").strip()
                for root in self._listing_pages(prefix=prefix, timeout=timeout)
                for node in root.findall(f".//{ns}Key")
                if (node.text or "").strip()
            ]
            return sorted(set(keys))
        except (urllib.error.URLError, OSError, ElementTree.ParseError, ValueError) as e:
            self.logger.warning("Failed to list object keys for prefix %s: %s", prefix, e)
            return None

    def list_objects(
        self, *, prefix: str, marker: str | None = None, timeout: int | None = None
    ) -> list[BucketObject] | None:
        """List objects under ``prefix`` strictly after ``marker`` with ETag and size; None on any failure."""
        ns = _S3_NS
        try:
            objects: set[BucketObject] = set()
            for root in self._listing_pages(prefix=prefix, timeout=timeout, marker=marker):
                for contents in root.findall(f".//{ns}Contents"):
                    key = _child_text(contents, f"{ns}Key")
                    etag = _child_text(contents, f"{ns}ETag").strip('"')
                    size_text = _child_text(contents, f"{ns}Size")
                    if not key or not etag or not size_text:
                        raise ValueError(f"incomplete listing entry for {prefix}")
                    size = int(size_text)
                    if size < 0:
                        raise ValueError(f"negative size for {key}")
                    objects.add(BucketObject(key=key, etag=etag, size=size))
            return sorted(objects, key=lambda obj: obj.key)
        except (urllib.error.URLError, OSError, ElementTree.ParseError, ValueError, http.client.HTTPException) as e:
            self.logger.warning("Failed to list objects for prefix %s: %s", prefix, e)
            return None

    def download_object(self, *, key: str, dest: Path, timeout: int | None = None) -> bool:
        """Stream one bucket object to ``dest``; returns False when the key does not exist."""
        url = f"{self.S3_LISTING_URL}/{'/'.join(urllib.parse.quote(part) for part in key.split('/'))}"
        partial = dest.with_name(dest.name + ".partial")
        timeout_seconds = timeout or self.DEFAULT_TIMEOUT_SECONDS
        dest.parent.mkdir(parents=True, exist_ok=True)
        attempt = 0
        while True:
            try:
                with self._request_semaphore:
                    self._wait_for_turn()
                    with (
                        urllib.request.urlopen(url, timeout=timeout_seconds) as response,  # noqa: S310
                        partial.open("wb") as out,
                    ):
                        while chunk := response.read(_DOWNLOAD_CHUNK_BYTES):
                            out.write(chunk)
                os.replace(partial, dest)
                return True
            except urllib.error.HTTPError as http_error:
                partial.unlink(missing_ok=True)
                if http_error.code == 404:
                    return False
                if not self._is_retryable_http_error(http_error) or attempt >= self.max_retries:
                    raise
                backoff = self._compute_backoff_seconds(attempt, http_error=http_error)
                self.logger.warning(
                    "Retryable HTTP error %s for %s (attempt %s/%s), backoff %.2fs",
                    http_error.code,
                    url,
                    attempt + 1,
                    self.max_retries + 1,
                    backoff,
                )
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
                partial.unlink(missing_ok=True)
                if attempt >= self.max_retries:
                    raise
                backoff = self._compute_backoff_seconds(attempt)
                self.logger.warning(
                    "Network error streaming %s (attempt %s/%s); backoff %.2fs",
                    url,
                    attempt + 1,
                    self.max_retries + 1,
                    backoff,
                )
            attempt += 1
            time.sleep(backoff)

    def _listing_pages(
        self, *, prefix: str, timeout: int | None, marker: str | None = None
    ) -> Iterator[ElementTree.Element]:
        """Yield each S3 ListObjects page for ``prefix`` from ``marker``; raises on a transport or stalled-marker failure."""
        while True:
            params: dict[str, str] = {"prefix": prefix}
            if marker is not None:
                params["marker"] = marker
            url = f"{self.S3_LISTING_URL}?{urllib.parse.urlencode(params)}"
            root = ElementTree.fromstring(self._read_url_bytes(url, timeout=timeout))  # noqa: S314
            yield root
            if not _is_truncated(root):
                return
            next_marker_node = root.find(f".//{_S3_NS}NextMarker")
            candidate = (next_marker_node.text or "").strip() if next_marker_node is not None else ""
            if not candidate:
                page_keys = [(node.text or "").strip() for node in root.findall(f".//{_S3_NS}Key")]
                candidate = next((key for key in reversed(page_keys) if key), "")
            if not candidate or (marker is not None and candidate <= marker):
                raise ValueError(f"listing marker did not advance for prefix {prefix}")
            marker = candidate

    def list_symbols_from_s3_xml_listing(
        self,
        *,
        dataset_prefix: str = "data/futures/um/daily/klines/",
        timeout: int | None = None,
    ) -> list[str]:
        """Parse every page of the S3 XML listing and return the symbols under ``dataset_prefix``.

        The bucket listing caps one response at 1000 common prefixes and the UM
        futures archive exceeds that, so pages are followed via ``marker`` until
        ``IsTruncated`` is false; an unpaginated read silently truncates the
        alphabetical tail of the universe. Any page failure returns ``[]`` (the
        historical contract) -- callers that must not mistake a failure for an
        empty universe fail closed on the empty result.
        """
        ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
        symbols: set[str] = set()
        marker: str | None = None
        try:
            while True:
                params: dict[str, str] = {"prefix": dataset_prefix, "delimiter": "/"}
                if marker is not None:
                    params["marker"] = marker
                query = urllib.parse.urlencode(params)
                url = f"{self.S3_LISTING_URL}?{query}"
                body = self._read_url_bytes(url, timeout=timeout)
                root = ElementTree.fromstring(body)  # noqa: S314
                prefixes = root.findall(f".//{ns}CommonPrefixes/{ns}Prefix")
                page_prefixes: list[str] = [(node.text or "").strip() for node in prefixes]
                for prefix in page_prefixes:
                    if not prefix.startswith(dataset_prefix):
                        continue
                    remain = prefix[len(dataset_prefix) :].strip("/")
                    if remain:
                        symbols.add(remain.split("/")[0])
                truncated_node = root.find(f".//{ns}IsTruncated")
                is_truncated = truncated_node is not None and (truncated_node.text or "").strip().lower() == "true"
                if not is_truncated or not page_prefixes:
                    break
                next_marker_node = root.find(f".//{ns}NextMarker")
                next_marker = (
                    (next_marker_node.text or "").strip()
                    if next_marker_node is not None and next_marker_node.text
                    else ""
                )
                marker = next_marker if next_marker else page_prefixes[-1]
            return sorted(symbols)
        except Exception as e:
            self.logger.warning("Failed to list symbols from Vision S3 XML listing: %s", e)
            return []

    def list_all_symbols(
        self,
        *,
        dataset_prefix: str = "data/futures/um/daily/klines/",
        timeout: int | None = None,
    ) -> list[str]:
        """Alias for docs name: list all symbols from Vision listing."""
        return self.list_symbols_from_s3_xml_listing(
            dataset_prefix=dataset_prefix,
            timeout=timeout,
        )
