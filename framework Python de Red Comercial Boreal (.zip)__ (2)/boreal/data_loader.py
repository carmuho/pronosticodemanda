from pathlib import Path
import pandas as pd
class DataLoader:
    def load(self,path):
        p=Path(path)
        if not p.is_file():raise FileNotFoundError(f'Archivo inexistente: {p}')
        ext=p.suffix.lower()
        if ext=='.csv':return pd.read_csv(p)
        if ext in ('.xlsx','.xls'):return pd.read_excel(p)
        if ext=='.parquet':return pd.read_parquet(p)
        if ext in ('.db','.sqlite','.sqlite3'):
            import sqlite3
            with sqlite3.connect(p) as conn:return pd.read_sql_query('SELECT * FROM ventas',conn)
        raise ValueError(f'Formato no soportado: {ext}')
