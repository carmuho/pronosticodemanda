from contextlib import closing
import sqlite3

import pandas as pd
import pytest

from boreal.data_loader import (
    CsvReader,
    DataLoader,
    DataReaderFactory,
    ExcelReader,
    ParquetReader,
    SQLiteReader,
)


@pytest.mark.parametrize(
    ("filename", "expected_reader"),
    [
        ("sales.CSV", CsvReader),
        ("sales.xlsx", ExcelReader),
        ("sales.xls", ExcelReader),
        ("sales.parquet", ParquetReader),
        ("sales.db", SQLiteReader),
        ("sales.sqlite", SQLiteReader),
        ("sales.sqlite3", SQLiteReader),
    ],
)
def test_factory_selects_reader_by_file_extension(
    tmp_path, filename, expected_reader
):
    reader = DataReaderFactory.create(tmp_path / filename)

    assert isinstance(reader, expected_reader)


def test_excel_reader_loads_workbook(tmp_path):
    path = tmp_path / "sales.xlsx"
    expected = pd.DataFrame(
        {"fecha": ["2024-01-01"], "categoria": ["Bebidas"], "unidades": [3]}
    )
    expected.to_excel(path, index=False)

    result = DataLoader().load(path)

    pd.testing.assert_frame_equal(result, expected)


def test_parquet_reader_loads_file_when_dependency_is_available(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "sales.parquet"
    expected = pd.DataFrame(
        {"fecha": ["2024-01-01"], "categoria": ["Bebidas"], "unidades": [3]}
    )
    expected.to_parquet(path, index=False)

    result = DataLoader().load(path)

    pd.testing.assert_frame_equal(result, expected)


def test_sqlite_reader_loads_sales_table(tmp_path):
    path = tmp_path / "sales.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "CREATE TABLE ventas (fecha TEXT, categoria TEXT, unidades INTEGER)"
        )
        connection.execute(
            "INSERT INTO ventas VALUES (?, ?, ?)",
            ("2024-01-01", "Bebidas", 3),
        )
        connection.commit()

    result = DataLoader().load(path)

    assert result.to_dict("records") == [
        {"fecha": "2024-01-01", "categoria": "Bebidas", "unidades": 3}
    ]
