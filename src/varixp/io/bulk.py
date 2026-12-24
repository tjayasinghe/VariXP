"""ESA's bulk Parquet files, read over HTTP without downloading whole files.

How a source maps to a file: files are partitioned by sky position into regions such as
``region=000`` or ``region=A02301``. A region name is a HEALPix path that starts every
``source_id`` inside it: one hexadecimal digit for the base pixel (0 to B), then one digit from
0 to 3 per level. Within a region, files are sorted by ``source_id``, and the footer of each
file gives the range covered by each of its row groups.

The epoch-spectrum files are a "golden sample": only sources brighter than G = 16. The full set
is not on the public bulk server.
"""

from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import cache, schema
from .schema import ArchiveError, source_number
from .transfer import BROKEN, TRIES
from .transfer import http as _http

BASE_URL = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
SPECTRA = "Golden_sample/XpEpochSpectrumGoldenSample"
PHOTOMETRY = "Photometry/EpochPhotometry"
MEAN_SPECTRA = "Spectroscopy/XpContinuousMeanSpectrum"
CONNECTIONS = 6
FOOTER_BYTES = 65536


def fetch_epochs(source_id: int, patience: float | None = None) -> pd.DataFrame:
    """Epoch spectra of one source from the bulk files.

    A row group is the smallest block that can be read, so this transfers about 130 MB (10 to
    30 s) whatever the source. Only the rows of this source are returned.
    """
    table, url = fetch_rows(SPECTRA, source_id)
    if not table.num_rows:
        raise KeyError(
            f"Source {source_id} has no spectra in ESA's bulk files, which only hold sources "
            'brighter than G = 16. Try source="archive".'
        )
    return schema.normalise(table.to_pandas(), schema.provenance("bulk", url))


def fetch_mean_spectrum(source_id: int, patience: float | None = None) -> pd.DataFrame:
    """ESA's mean spectrum of one source, as one row of coefficients, errors and correlations."""
    names = [f"{b}_{x}" for b in ("bp", "rp") for x in schema.MEAN_COLUMNS]
    table, _ = fetch_rows(MEAN_SPECTRA, source_id, ["source_id", *names])
    if not table.num_rows:
        raise KeyError(f"Gaia DR4 has no mean BP/RP spectrum of source {source_id}.")
    return table.to_pandas()


def fetch_rows(product: str, source_id: int, columns: list[str] | None = None):
    """``(table, url)``: all rows of one source in a bulk product. The table can be empty."""
    source_id = source_number(source_id)
    table = pa.table({})
    for refresh in (False, True):  # ESA may have replaced the files since the index was made
        index, fresh = _index(product, source_id, refresh)
        blocks = [b for b in index if b["min"] <= source_id <= b["max"]]
        try:
            tables = [_read_block(b, source_id, columns) for b in blocks]
        except (ArchiveError, pa.ArrowException):
            if fresh:
                raise
            continue
        table = pa.concat_tables(tables) if tables else table
        if table.num_rows or fresh:
            break
    return table, " ".join(dict.fromkeys(b["url"] for b in blocks))


def region_of(source_id: int, regions: set[str]) -> str | None:
    """Name of the region that contains a source, or ``None`` if no region does."""
    pixel = int(source_id) >> 35  # HEALPix level 12, nested
    path = f"{pixel >> 24:X}" + "".join(str(pixel >> 2 * k & 3) for k in reversed(range(12)))
    return next((path[:n] for n in range(1, len(path) + 1) if path[:n] in regions), None)


def _files(product: str, refresh: bool) -> list[str]:
    """Every file of a product, from the list that ESA publishes beside it (2 MB, cached)."""
    path = cache.entry("bulk", f"{product.split('/')[-1]}_files.txt")

    def make() -> None:
        content, _ = _get(f"{BASE_URL}{product}/_data_file_sizes.txt")
        if b"region=" not in content:
            raise ArchiveError(
                "ESA's bulk server sent something that is not its list of files, perhaps a "
                "notice. Try again later."
            )
        cache.replace(path, lambda temporary: temporary.write_bytes(content))

    lines = cache.keep(path, make, lambda p: p.read_text("utf-8"), refresh).splitlines()
    return [line.split()[0].removeprefix("./") for line in lines if "region=" in line]


def _index(product: str, source_id: int, refresh: bool) -> tuple[list[dict], bool]:
    """Source range of every row group in this source's region, and whether it was read now.

    Reads the footers only, then keeps the result.
    """
    files = _files(product, refresh)
    region = region_of(source_id, {f.split("region=")[1].split("/")[0] for f in files})
    if region is None:
        return [], refresh
    path = cache.entry("bulk", f"{product.split('/')[-1]}_{region}.json")
    fresh = []

    def make() -> None:
        urls = [f"{BASE_URL}{product}/{f}" for f in files if f"region={region}/" in f]
        with ThreadPoolExecutor(CONNECTIONS) as pool:
            blocks = [b for found in pool.map(_blocks, urls) for b in found]
        cache.replace(path, lambda temporary: temporary.write_text(json.dumps(blocks), "utf-8"))
        fresh.append(True)

    return cache.keep(path, make, lambda p: json.loads(p.read_text("utf-8")), refresh), bool(fresh)


def _blocks(url: str) -> list[dict]:
    parquet = pq.ParquetFile(RangeReader(url), pre_buffer=False)
    column = parquet.schema_arrow.names.index("source_id")
    groups = [parquet.metadata.row_group(k) for k in range(parquet.metadata.num_row_groups)]
    ranges = [g.column(column).statistics for g in groups]
    return [{"url": url, "group": k, "min": r.min, "max": r.max} for k, r in enumerate(ranges)]


def _read_block(block: dict, source_id: int, columns: list[str] | None) -> pa.Table:
    parquet = pq.ParquetFile(RangeReader(block["url"]), pre_buffer=False)
    names = columns or parquet.schema_arrow.names
    group = parquet.metadata.row_group(block["group"])
    size = dict.fromkeys(names, 0)
    for k in range(group.num_columns):
        name = group.column(k).path_in_schema.split(".")[0]
        if name in size:
            size[name] += group.column(k).total_compressed_size
    shares: list[list[str]] = [[] for _ in range(min(CONNECTIONS, len(names)))]
    for name in sorted(names, key=size.get, reverse=True):
        min(shares, key=lambda share: sum(size[n] for n in share)).append(name)

    def read(share: list[str]) -> pa.Table:
        source = pq.ParquetFile(RangeReader(block["url"]), pre_buffer=False)
        wanted = list(dict.fromkeys(["source_id", *share]))
        table = source.read_row_group(block["group"], columns=wanted, use_threads=False)
        return table.filter(pc.equal(table["source_id"], source_id))

    with ThreadPoolExecutor(len(shares)) as pool:
        parts = list(pool.map(read, shares))
    found = {name: part[name] for part in parts for name in part.column_names}
    return pa.table({name: found[name] for name in names})


def _get(url: str, span: str | None = None) -> tuple[bytes, dict]:
    """Contents and headers of a file or of the bytes ``span``, asking again if that breaks off."""
    headers = {"Accept-Encoding": "identity"} | ({"Range": f"bytes={span}"} if span else {})
    problem = ""
    for attempt in range(TRIES):
        if attempt:
            time.sleep(attempt)
        try:
            reply = _http().get(url, headers=headers, timeout=(15, 60))
        except BROKEN as error:
            problem = type(error).__name__
            continue
        if reply.status_code >= 400:
            raise ArchiveError(f"ESA's bulk server answered HTTP {reply.status_code} for {url}.")
        if span and reply.status_code != 206:
            problem = "it ignored the request for a part of the file"
        elif span and "-" in span[1:] and len(reply.content) != _length(span):
            problem = "part of the answer is missing"
        else:
            return reply.content, reply.headers
    raise ArchiveError(
        f"ESA's bulk server cannot be read ({problem}). Check the internet connection or try "
        f"again later. The file was {url}."
    )


def _length(span: str) -> int:
    first, last = map(int, span.split("-"))
    return last - first + 1


class RangeReader(io.RawIOBase):
    """A remote file that downloads only the bytes that are read. The footer is read once."""

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.position = 0
        self.footer, self.size = self._fetch(f"-{FOOTER_BYTES}")

    def _fetch(self, span: str) -> tuple[bytes, int]:
        content, headers = _get(self.url, span)
        return content, int(headers["Content-Range"].split("/")[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = [0, self.position, self.size][whence] + offset
        return self.position

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.position + n)
        start, footer_start = self.position, self.size - len(self.footer)
        if start >= end:
            return b""
        if start >= footer_start:
            data = self.footer[start - footer_start : end - footer_start]
        else:
            data, _ = self._fetch(f"{start}-{end - 1}")
        self.position = end
        return data
