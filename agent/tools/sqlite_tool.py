"""SQLite database tool."""
import sqlite3
from pathlib import Path

class SQLiteTool:
    def __init__(self, db_path="data/northwind.sqlite"):
        self.db_path = Path(db_path)
    
    def get_schema(self) -> str:
        """Get database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        
        schema_parts = []
        for table in tables:
            # Quote table name to handle spaces
            cursor.execute(f'PRAGMA table_info("{table}")')
            columns = cursor.fetchall()
            col_defs = ", ".join([f'"{col[1]}" {col[2]}' for col in columns])
            schema_parts.append(f'"{table}"({col_defs})')
        
        conn.close()
        return "; ".join(schema_parts)
    
    def execute(self, sql: str) -> tuple[list[dict], str]:
        """Execute SQL and return results or error."""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute(sql)
            rows = cursor.fetchall()
            
            # Convert to list of dicts
            results = [dict(row) for row in rows]
            
            conn.close()
            return results, ""
        
        except Exception as e:
            return [], str(e)