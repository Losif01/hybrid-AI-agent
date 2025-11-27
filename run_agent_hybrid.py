#!/usr/bin/env python3
"""Main entrypoint for Retail Analytics Copilot."""
import click
import json
from pathlib import Path
from rich.console import Console
from agent.graph_hybrid import create_hybrid_graph

console = Console()

@click.command()
@click.option('--batch', required=True, help='Input JSONL file with questions')
@click.option('--out', required=True, help='Output JSONL file for results')
def main(batch: str, out: str):
    """Run the Retail Analytics Copilot in batch mode."""
    console.print(f"[bold blue]Loading questions from {batch}...[/bold blue]")
    
    # Load questions
    questions = []
    try:
        with open(batch, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    questions.append(json.loads(line))
                except json.JSONDecodeError as e:
                    console.print(f"[red]Error parsing line {line_num}: {e}[/red]")
                    console.print(f"[yellow]Line content: {line[:100]}...[/yellow]")
                    raise
    except FileNotFoundError:
        console.print(f"[red]Error: File {batch} not found[/red]")
        console.print("[yellow]Run: python create_sample_questions.py[/yellow]")
        return
    
    console.print(f"[green]Loaded {len(questions)} questions[/green]")
    
    # Create graph
    graph = create_hybrid_graph()
    
    # Process each question
    results = []
    for i, q in enumerate(questions, 1):
        console.print(f"\n[bold cyan]Processing {i}/{len(questions)}: {q['id']}[/bold cyan]")
        console.print(f"Question: {q['question']}")
        
        try:
            result = graph.invoke({
                "question": q["question"],
                "format_hint": q["format_hint"],
                "question_id": q["id"],
                "route": "",
                "retrieved_chunks": [],
                "constraints": {},
                "sql_query": "",
                "sql_result": None,
                "sql_error": "",
                "final_answer": None,
                "confidence": 0.0,
                "explanation": "",
                "citations": [],
                "repair_count": 0,
                "trace": []
            })
            
            output = {
                "id": q["id"],
                "final_answer": result["final_answer"],
                "sql": result.get("sql_query", ""),
                "confidence": result.get("confidence", 0.0),
                "explanation": result.get("explanation", ""),
                "citations": result.get("citations", [])
            }
            
            console.print(f"[green]✓ Answer: {output['final_answer']}[/green]")
            console.print(f"Confidence: {output['confidence']:.2f}")
            
        except Exception as e:
            console.print(f"[red]✗ Error: {str(e)}[/red]")
            import traceback
            traceback.print_exc()
            output = {
                "id": q["id"],
                "final_answer": None,
                "sql": "",
                "confidence": 0.0,
                "explanation": f"Error: {str(e)}",
                "citations": []
            }
        
        results.append(output)
    
    # Write outputs
    with open(out, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    console.print(f"\n[bold green]✓ Results written to {out}[/bold green]")

if __name__ == '__main__':
    main()