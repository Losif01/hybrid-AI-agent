"""DSPy Signatures and Modules."""
import dspy
from typing import Literal

import dspy
from typing import Literal

class RouterSignature(dspy.Signature):
    """Route question to appropriate pipeline."""
    question = dspy.InputField(desc="User question")
    route_type: Literal["rag", "sql", "hybrid"] = dspy.OutputField(desc="Route: rag, sql, or hybrid")

class NLToSQLSignature(dspy.Signature):
    """Convert natural language to SQL."""
    question = dspy.InputField(desc="User question")
    db_schema = dspy.InputField(desc="Database schema")
    constraints = dspy.InputField(desc="Extracted constraints from docs")
    sql_query: str = dspy.OutputField(desc="Valid SQLite query")

class SynthesisSignature(dspy.Signature):
    """Synthesize final answer."""
    question = dspy.InputField(desc="User question")
    format_hint = dspy.InputField(desc="Expected output format")
    retrieved_chunks = dspy.InputField(desc="Retrieved document chunks")
    sql_result = dspy.InputField(desc="SQL query results")
    constraints = dspy.InputField(desc="Extracted constraints")
    final_answer: str = dspy.OutputField(desc="Final answer matching format")
    explanation: str = dspy.OutputField(desc="Brief explanation (max 2 sentences)")
    confidence: float = dspy.OutputField(desc="Confidence score 0-1")

class RouterModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.ChainOfThought(RouterSignature)
    
    def forward(self, question):
        q_lower = question.lower()
        
        # Pure RAG: policy/catalog/KPI definitions (no temporal/aggregation)
        rag_keywords = ["policy", "return window", "catalog", "category", "unopened", "perishable"]
        if any(word in q_lower for word in rag_keywords):
            # But check if it also needs SQL aggregation
            if not any(agg in q_lower for agg in ["total", "sum", "top", "highest", "revenue", "quantity", "customer", "aov", "margin"]):
                return dspy.Prediction(route_type="rag")
        
        # Pure SQL: aggregations, rankings, time-based (no policy/definition lookups)
        sql_keywords = ["all-time", "alltime", "top 3", "top3"]
        if any(word in q_lower for word in sql_keywords):
            return dspy.Prediction(route_type="sql")
        
        # Hybrid: marketing calendar dates + aggregations
        hybrid_keywords = ["summer", "winter", "1997", "during", "aov", "margin"]
        if any(word in q_lower for word in hybrid_keywords):
            # These need both doc lookup (for dates/definitions) AND SQL execution
            return dspy.Prediction(route_type="hybrid")
        
        # Default to SQL for aggregation queries
        if any(word in q_lower for word in ["total", "top", "revenue", "quantity", "sold", "customer", "highest"]):
            return dspy.Prediction(route_type="sql")
        
        # Default fallback
        return dspy.Prediction(route_type="hybrid")

class NLToSQLModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.ChainOfThought(NLToSQLSignature)
    
    def forward(self, question, db_schema, constraints):
        result = self.predict(
            question=question,
            db_schema=db_schema,
            constraints=constraints
        )
        
        # Post-process: Replace unsupported date functions
        sql = result.sql_query
        sql = sql.replace("MONTH(", "strftime('%m', ")
        sql = sql.replace("YEAR(", "strftime('%Y', ")
        
        # Quote table names exactly as they appear in the database
        tables_to_quote = [
            "Orders", "Order Details", "Products", "Categories", "Customers",
            "Employees", "Shippers", "Suppliers", "Regions", "Territories"
        ]
        for table in tables_to_quote:
            sql = sql.replace(f" {table} ", f' "{table}" ')
            sql = sql.replace(f" {table}.", f' "{table}".')
            sql = sql.replace(f"({table} ", f'("{table}" ')
            sql = sql.replace(f"({table}.", f'("{table}".')
        
        result.sql_query = sql
        return result
class SynthesizerModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.ChainOfThought(SynthesisSignature)
    
    def forward(self, question, format_hint, retrieved_chunks, sql_result, constraints):
        result = self.predict(
            question=question,
            format_hint=format_hint,
            retrieved_chunks=retrieved_chunks,
            sql_result=sql_result,
            constraints=constraints
        )
        return result