import logging
import sqlite3
from abc import ABC, abstractmethod
from contextlib import closing
from pathlib import Path

import pandas as pd

from .errors import ErrorLogging

logger = logging.getLogger(__name__)


class DataReader(ABC):
    """Interfaz para lectores de los formatos de entrada soportados."""

    @abstractmethod
    def read(self, path: Path) -> pd.DataFrame:
        """Lee un archivo y devuelve su contenido como DataFrame."""


class CsvReader(DataReader):
    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path)


class ExcelReader(DataReader):
    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_excel(path)


class ParquetReader(DataReader):
    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_parquet(path)


class SQLiteReader(DataReader):
    def read(self, path: Path) -> pd.DataFrame:
        # Cerrar explícitamente la conexión al terminar de consultar la tabla.
        with closing(sqlite3.connect(path)) as connection:
            return pd.read_sql_query("SELECT * FROM ventas", connection)


class DataReaderFactory:
    """Selecciona el lector adecuado a partir de la extensión del archivo."""

    _readers: dict[str, type[DataReader]] = {
        ".csv": CsvReader,
        ".xlsx": ExcelReader,
        ".xls": ExcelReader,
        ".parquet": ParquetReader,
        ".db": SQLiteReader,
        ".sqlite": SQLiteReader,
        ".sqlite3": SQLiteReader,
    }

    @classmethod
    def create(cls, path: Path) -> DataReader:
        """Construye el lector correspondiente o informa si el formato no existe."""
        extension = path.suffix.lower()
        reader_type = cls._readers.get(extension)
        if reader_type is None:
            raise ValueError(f"Formato no soportado: {extension}")
        return reader_type()


class DataLoader:
    """Valida la ruta de entrada y delega la lectura a la fábrica de formatos."""

    @ErrorLogging.log_errors("Loading input data")
    def load(self, path) -> pd.DataFrame:
        file_path = Path(path)
        logger.info("Loading input data from %s", file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Archivo inexistente: {file_path}")

        reader = DataReaderFactory.create(file_path)
        return reader.read(file_path)
