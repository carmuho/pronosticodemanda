import logging

import pytest

from boreal.data_loader import DataLoader


def test_loader_logs_errors_and_preserves_exception(caplog, tmp_path):
    missing_file = tmp_path / "missing.csv"

    with caplog.at_level(logging.ERROR, logger="boreal.data_loader"):
        with pytest.raises(FileNotFoundError, match="Archivo inexistente"):
            DataLoader().load(missing_file)

    assert "Loading input data failed" in caplog.text
