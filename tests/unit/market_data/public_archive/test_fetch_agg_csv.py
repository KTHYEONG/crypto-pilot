from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pyarrow as pa
import pytest

from src.market_data.public_archive.fetch import (
    iter_agg_trade_batches,
    iter_agg_trade_csv_batches,
)

_HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"


def _body(header: bool) -> str:
    rows = "".join(
        f"{i},100.5,2.25,{i},{i},{1705270200000 + i},{'true' if i % 2 else 'false'}\n" for i in range(2_000)
    )
    return f"{_HEADER}\n{rows}" if header else rows


@pytest.mark.parametrize("header", [True, False])
def test_csv_batches_equal_zip_batches(tmp_path: Path, header: bool) -> None:
    body = _body(header)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("a.csv", body)
    csv_path = tmp_path / "a.csv"
    csv_path.write_text(body, encoding="utf-8")

    from_zip = pa.Table.from_batches(list(iter_agg_trade_batches(buffer.getvalue(), block_bytes=4_096)))
    from_csv = pa.Table.from_batches(list(iter_agg_trade_csv_batches(csv_path, block_bytes=4_096)))

    assert from_csv.schema == from_zip.schema
    assert from_csv.equals(from_zip)
    assert from_csv.num_rows == 2_000
