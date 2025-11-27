"""Simple TF-IDF retriever."""
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class Retriever:
    def __init__(self, docs_dir="docs"):
        self.docs_dir = Path(docs_dir)
        self.chunks = []
        self.vectorizer = None
        self.tfidf_matrix = None
        self._load_and_index()
    
    def _load_and_index(self):
        """Load docs and create TF-IDF index."""
        if not self.docs_dir.exists():
            print(f"Warning: docs directory {self.docs_dir} does not exist")
            return
        
        md_files = list(self.docs_dir.glob("*.md"))
        if not md_files:
            print(f"Warning: no .md files found in {self.docs_dir}")
            return
        
        print(f"Loading {len(md_files)} documents from {self.docs_dir}")
        
        for doc_file in md_files:
            try:
                content = doc_file.read_text(encoding='utf-8')
                
                # Split into lines first
                lines = content.splitlines()
                
                # Group lines into chunks by headers or combine small groups
                chunks_from_doc = []
                current_chunk = []
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    # Start new chunk on headers
                    if line.startswith('#'):
                        if current_chunk:
                            chunks_from_doc.append(' '.join(current_chunk))
                            current_chunk = []
                        current_chunk.append(line)
                    else:
                        current_chunk.append(line)
                
                # Add last chunk
                if current_chunk:
                    chunks_from_doc.append(' '.join(current_chunk))
                
                # If no chunks created, use whole content
                if not chunks_from_doc:
                    chunks_from_doc = [content]
                
                print(f"  {doc_file.name}: {len(chunks_from_doc)} chunks")
                
                for i, chunk_content in enumerate(chunks_from_doc):
                    if chunk_content and len(chunk_content) > 10:
                        chunk_id = f"{doc_file.stem}::chunk{i}"
                        self.chunks.append({
                            "id": chunk_id,
                            "content": chunk_content,
                            "source": doc_file.name
                        })
            except Exception as e:
                print(f"Error loading {doc_file}: {e}")
                import traceback
                traceback.print_exc()
        
        print(f"Total chunks loaded: {len(self.chunks)}")
        
        # Print sample chunks for debugging
        if self.chunks:
            print("Sample chunks:")
            for chunk in self.chunks[:3]:
                print(f"  {chunk['id']}: {chunk['content'][:80]}...")
        
        # Build TF-IDF index
        if self.chunks:
            corpus = [c["content"] for c in self.chunks]
            self.vectorizer = TfidfVectorizer(stop_words='english', max_features=200)
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
            print(f"TF-IDF index built with {self.tfidf_matrix.shape[1]} features")
    
    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Retrieve top-k relevant chunks."""
        if not self.chunks:
            print("Warning: No chunks available for retrieval")
            return []
        
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                results.append({
                    **self.chunks[idx],
                    "score": float(similarities[idx])
                })
        
        print(f"Retrieved {len(results)} chunks for query: {query[:50]}...")
        return results