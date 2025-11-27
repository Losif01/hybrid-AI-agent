"""LangGraph implementation with 6+ nodes and repair loop."""
from typing import TypedDict, Literal, Any, Optional
import dspy
import traceback
from langgraph.graph import StateGraph, END
from agent.dspy_signatures import RouterModule, NLToSQLModule, SynthesizerModule
from agent.rag.retrieval import Retriever
from agent.tools.sqlite_tool import SQLiteTool

class AgentState(TypedDict, total=False):
    question: str
    format_hint: str
    question_id: str
    route: str
    retrieved_chunks: list
    constraints: dict
    sql_query: str
    sql_result: Optional[Any]
    sql_error: str
    final_answer: Any
    confidence: float
    explanation: str
    citations: list
    repair_count: int
    trace: list

def create_hybrid_graph():
    """Create the LangGraph with all nodes."""
    
    # Initialize components
    lm = dspy.LM(
        model='ollama_chat/phi3.5:3.8b-mini-instruct-q4_K_M',
        api_base='http://localhost:11434',
        api_key='',
        max_tokens=500
    )
    dspy.settings.configure(lm=lm)
    
    router = RouterModule()
    nl_to_sql = NLToSQLModule()
    synthesizer = SynthesizerModule()
    retriever = Retriever()
    sql_tool = SQLiteTool()
    
    # Node 1: Router
    def route_node(state: AgentState) -> AgentState:
        """Determine if query needs RAG, SQL, or hybrid."""
        try:
            route = router(question=state["question"])
            state["route"] = route.route_type
            print(f"Routed to: {route.route_type}")
            state["trace"] = state.get("trace", []) + [{"node": "router", "route": route.route_type}]
        except Exception as e:
            print(f"Router error: {e}, defaulting to hybrid")
            state["route"] = "hybrid"
            state["trace"] = [{"node": "router", "route": "hybrid", "error": str(e)}]
        return state
    
    # Node 2: Retriever
    def retriever_node(state: AgentState) -> AgentState:
        """Retrieve relevant document chunks."""
        try:
            if state.get("route", "hybrid") in ["rag", "hybrid"]:
                chunks = retriever.retrieve(state["question"], top_k=3)
                state["retrieved_chunks"] = chunks
                print(f"Retrieved {len(chunks)} chunks")
            else:
                state["retrieved_chunks"] = []
            state["trace"].append({"node": "retriever", "chunks_count": len(state.get("retrieved_chunks", []))})
        except Exception as e:
            print(f"Retriever error: {e}")
            traceback.print_exc()
            state["retrieved_chunks"] = []
            state["trace"].append({"node": "retriever", "error": str(e)})
        return state
    
    # Node 3: Planner
    def planner_node(state: AgentState) -> AgentState:
        """Extract constraints from docs."""
        constraints = {}
        try:
            for chunk in state.get("retrieved_chunks", []):
                content = chunk.get("content", "").lower()
                # Extract KPI definitions
                if "aov" in content or "average order value" in content:
                    constraints["aov_definition"] = "SUM(UnitPrice*Quantity*(1-Discount))/COUNT(DISTINCT OrderID)"
                if "gross margin" in content or "margin" in content:
                    constraints["margin_definition"] = "(UnitPrice - CostOfGoods) * Quantity * (1 - Discount)"
                # Extract policy info
                if "return" in content or "policy" in content:
                    constraints["has_policy"] = True
            
            state["constraints"] = constraints
            print(f"Extracted constraints: {list(constraints.keys())}")
            state["trace"].append({"node": "planner", "constraints": list(constraints.keys())})
        except Exception as e:
            print(f"Planner error: {e}")
            traceback.print_exc()
            state["constraints"] = {}
            state["trace"].append({"node": "planner", "error": str(e)})
        return state
    
    # Node 4: NL→SQL
    def nl_to_sql_node(state: AgentState) -> AgentState:
        """Generate SQL query."""
        try:
            if state.get("route", "hybrid") in ["sql", "hybrid"]:
                schema = sql_tool.get_schema()
                constraints_str = str(state.get("constraints", {}))
                result = nl_to_sql(
                    question=state["question"],
                    db_schema=schema,
                    constraints=constraints_str
                )
                state["sql_query"] = result.sql_query
                print(f"Generated SQL: {state['sql_query'][:100]}...")
            else:
                state["sql_query"] = ""
            state["trace"].append({"node": "nl_to_sql", "query_length": len(state.get("sql_query", ""))})
        except Exception as e:
            print(f"NL to SQL error: {e}")
            traceback.print_exc()
            state["sql_query"] = ""
            state["sql_error"] = str(e)
            state["trace"].append({"node": "nl_to_sql", "error": str(e)})
        return state
    
    # Node 5: Executor
    def executor_node(state: AgentState) -> AgentState:
        """Execute SQL query."""
        try:
            if state.get("sql_query", ""):
                results, error = sql_tool.execute(state["sql_query"])
                if error:
                    state["sql_error"] = error
                    state["sql_result"] = None
                    print(f"SQL Error: {error}")
                else:
                    state["sql_result"] = results if results else []
                    state["sql_error"] = ""
                    print(f"SQL Results: {len(state['sql_result'])} rows")
            else:
                state["sql_result"] = []
            
            # Fix: Handle None case
            result_count = len(state.get("sql_result", []) or [])
            state["trace"].append({"node": "executor", "result_count": result_count})
        except Exception as e:
            print(f"Executor error: {e}")
            traceback.print_exc()
            state["sql_error"] = str(e)
            state["sql_result"] = []
            state["trace"].append({"node": "executor", "error": str(e)})
        return state
    
    # Node 6: Synthesizer
    def synthesizer_node(state: AgentState) -> AgentState:
        """Synthesize final answer with citations."""
        try:
            result = synthesizer(
                question=state["question"],
                format_hint=state.get("format_hint", ""),
                retrieved_chunks=str(state.get("retrieved_chunks", [])),
                sql_result=str(state.get("sql_result", [])),
                constraints=str(state.get("constraints", {}))
            )
            state["final_answer"] = result.final_answer
            state["explanation"] = result.explanation
            state["confidence"] = float(result.confidence) if result.confidence else 0.5
            state["citations"] = [c.get("source", "") for c in state.get("retrieved_chunks", [])]
            state["trace"].append({"node": "synthesizer", "confidence": state["confidence"]})
        except Exception as e:
            print(f"Synthesizer error: {e}")
            traceback.print_exc()
            state["final_answer"] = "Error synthesizing answer"
            state["explanation"] = str(e)
            state["confidence"] = 0.0
            state["trace"].append({"node": "synthesizer", "error": str(e)})
        return state
    
    # Node 7: Repair loop
    def repair_node(state: AgentState) -> AgentState:
        """Repair SQL or output if needed."""
        repair_count = state.get("repair_count", 0)
        try:
            if state.get("sql_error") and repair_count < 2:
                print(f"Attempting repair (attempt {repair_count + 1})")
                # Try to fix common SQL issues
                sql = state.get("sql_query", "")
                if "LIMIT" not in sql.upper():
                    sql += " LIMIT 100"
                state["sql_query"] = sql
                state["repair_count"] = repair_count + 1
                state["trace"].append({"node": "repair", "attempt": repair_count + 1})
        except Exception as e:
            print(f"Repair error: {e}")
            state["trace"].append({"node": "repair", "error": str(e)})
        return state
    
    def should_repair(state: AgentState) -> Literal["repair", "synthesize"]:
        """Decide if we need to repair."""
        if state.get("sql_error") and state.get("repair_count", 0) < 2:
            return "repair"
        return "synthesize"
    
    def should_execute(state: AgentState) -> Literal["execute", "synthesize"]:
        """Decide if we need to execute SQL."""
        if state.get("route", "hybrid") in ["sql", "hybrid"] and state.get("sql_query"):
            return "execute"
        return "synthesize"
    
    # Build graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("router", route_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("nl_to_sql", nl_to_sql_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("repair", repair_node)
    workflow.add_node("synthesizer", synthesizer_node)
    
    # Add edges
    workflow.set_entry_point("router")
    workflow.add_edge("router", "retriever")
    workflow.add_edge("retriever", "planner")
    workflow.add_edge("planner", "nl_to_sql")
    workflow.add_conditional_edges("nl_to_sql", should_execute, {
        "execute": "executor",
        "synthesize": "synthesizer"
    })
    workflow.add_conditional_edges("executor", should_repair, {
        "repair": "repair",
        "synthesize": "synthesizer"
    })
    workflow.add_edge("repair", "executor")
    workflow.add_edge("synthesizer", END)
    
    return workflow.compile()