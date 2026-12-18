import json
import time
import numpy as np
import networkx as nx
import ollama
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# === KONFIGURACJA ===
GRAPH_PATH = "mne_semantic_graph.json"
TUTORIALS_PATH = "mne_tutorials.json"
EMBEDDINGS_PATH = "mne_node_embeddings.npz"  # format binarny NumPy (.npz)

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:7b-instruct-q4_K_M"
RERANKER_MODEL = "BAAI/bge-reranker-base"

client = ollama.Client()

# === 1. ŁADOWANIE DANYCH (raz na starcie) ===
print("Ładuję dane...")
with open(GRAPH_PATH, "r", encoding="utf-8") as f:
    raw_graph = json.load(f)

with open(TUTORIALS_PATH, "r", encoding="utf-8") as f:
    raw_tutorials = json.load(f)

# Słownik wszystkich sekcji: {"Tytuł tutoriala :: Tytuł sekcji": "treść..."}
sections_map = {}
for category in raw_tutorials:
    for tut in category["data"]:
        for sec in tut["data"]:
            text = sec.get("text", "").strip()
            if len(text) >= 50:
                sec_id = f"{tut['name']} :: {sec['name']}"
                sections_map[sec_id] = text

# Budowa grafu NetworkX (do przechodzenia po sąsiadach)
G = nx.Graph()
for node_id, info in raw_graph["nodes"].items():
    G.add_node(node_id, type=info.get("type", ""), sources=info.get("sources", []))

for edge in raw_graph["edges"]:
    src, tgt = edge.get("source"), edge.get("target")
    if src and tgt:
        G.add_edge(
            src,
            tgt,
            relation=edge.get("relation", ""),
            description=edge.get("description", ""),
            source_section=edge.get("source_section", ""),
        )

# Indeks BM25 na tekście sekcji
sec_ids = list(sections_map.keys())
bm25_corpus = [f"{sid} {sections_map[sid]}".lower().split() for sid in sec_ids]
bm25 = BM25Okapi(bm25_corpus)

# Ładowanie embeddingów węzłów z pliku .npz do macierzy NumPy
emb_data = np.load(EMBEDDINGS_PATH, allow_pickle=True)
loaded_node_ids = [str(n) for n in emb_data["node_ids"]]
loaded_matrix = emb_data["embeddings"].astype(np.float32)

# Filtrujemy tylko węzły, które faktycznie są w grafie
valid_indices = [i for i, n in enumerate(loaded_node_ids) if n in raw_graph["nodes"]]
node_names = [loaded_node_ids[i] for i in valid_indices]
node_matrix = loaded_matrix[valid_indices]
node_matrix /= np.linalg.norm(node_matrix, axis=1, keepdims=True) + 1e-10

# Reranker na CPU (nie zabiera pamięci Ollamie)
print("Ładuję reranker na CPU...")
reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
print("Gotowe!\n")


# === 2. FUNKCJE PIPELINE'U RAG ===

def rewrite_query_pl_to_en(user_query: str) -> str:
    """Tłumaczy pytanie użytkownika pod wyszukiwanie w angielskiej dokumentacji MNE-Python."""
    prompt = f"""Przetłumacz poniższe pytanie użytkownika na krótkie angielskie zapytanie wyszukiwania (search query) używające terminów biblioteki MNE-Python (EEG/MEG).
Zwróć TYLKO samo zapytanie po angielsku, bez żadnego komentarza.

Pytanie: {user_query}"""
    res = client.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        keep_alive="15m",
        options={"temperature": 0.0, "num_predict": 32},
    )
    return res.message.content.strip()


def hybrid_search_rrf(en_query: str, top_k: int = 15, k_rrf: int = 60):
    """Łączy wyszukiwanie BM25 (sekcje) + Embeddingi (węzły -> sekcje) + 1 skok po grafie."""
    # A) BM25 po pełnym tekście sekcji
    tokens = en_query.lower().split()
    bm25_scores = bm25.get_scores(tokens)
    bm25_top_idx = np.argsort(bm25_scores)[::-1][:top_k]
    bm25_ranked = [sec_ids[i] for i in bm25_top_idx if bm25_scores[i] > 0]

    # B) Embeddingi węzłów grafu (nowa metoda client.embed)
    q_emb = np.array(
        client.embed(model=EMBED_MODEL, input=en_query).embeddings[0],
        dtype=np.float32,
    )
    q_emb /= np.linalg.norm(q_emb) + 1e-10
    sims = node_matrix @ q_emb
    top_node_idx = np.argsort(sims)[::-1][:8]
    matched_nodes = [node_names[i] for i in top_node_idx]

    # C) Graph Traversal: zbieramy sekcje z trafionych węzłów + ich sąsiadów (1 skok)
    graph_ranked = []
    graph_facts = []
    seen_secs = set()

    for node in matched_nodes:
        for src in raw_graph["nodes"][node].get("sources", []):
            if src in sections_map and src not in seen_secs:
                graph_ranked.append(src)
                seen_secs.add(src)
        if node in G:
            for neighbor in G.neighbors(node):
                edge_data = G.get_edge_data(node, neighbor)
                fact = f"{node} -[{edge_data.get('relation', '')}]-> {neighbor}: {edge_data.get('description', '')}"
                if fact not in graph_facts:
                    graph_facts.append(fact)

    # D) Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    for rank, sid in enumerate(bm25_ranked):
        rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (k_rrf + rank + 1)
    for rank, sid in enumerate(graph_ranked):
        rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (k_rrf + rank + 1)

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    candidate_secs = [sid for sid, _ in fused]
    return candidate_secs, graph_facts[:12]


def rerank_sections(query: str, candidate_sec_ids: list, top_n: int = 4):
    """Przesiewa kandydatów cross-encoderem i zostawia tylko Top N perełek."""
    if not candidate_sec_ids:
        return []
    pairs = [(query, sections_map[sid][:1500]) for sid in candidate_sec_ids]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidate_sec_ids, scores), key=lambda x: x[1], reverse=True)
    return [sid for sid, _ in ranked[:top_n]]


def run_rag_test(user_query: str):
    t_start = time.time()

    # 1. Query rewriting (7B)
    t0 = time.time()
    en_query = rewrite_query_pl_to_en(user_query)
    print(f"[1. Rewrite] ({time.time()-t0:.2f}s) -> '{en_query}'")

    # 2. Hybrid Search + Graph Traversal
    t0 = time.time()
    candidates, graph_facts = hybrid_search_rrf(en_query, top_k=15)
    print(f"[2. Hybrid+Graf] ({time.time()-t0:.2f}s) -> {len(candidates)} kandydatów, {len(graph_facts)} relacji")

    # 3. Reranking (CPU)
    t0 = time.time()
    top_secs = rerank_sections(en_query, candidates, top_n=4)
    print(f"[3. Reranker] ({time.time()-t0:.2f}s) -> Wybrane sekcje:")
    for s in top_secs:
        print(f"    - {s}")

    # 4. Budowa kontekstu
    context_parts = []
    if graph_facts:
        context_parts.append("=== POWIĄZANE RELACJE Z GRAFU ===\n" + "\n".join(graph_facts))
    for sid in top_secs:
        context_parts.append(f"=== ŹRÓDŁO: {sid} ===\n{sections_map[sid][:2000]}")
    context = "\n\n".join(context_parts)

    # 5. Finalna odpowiedź LLM-a (7B)
    prompt = f"""Jesteś ekspertem biblioteki MNE-Python (EEG/MEG).
Odpowiedz na pytanie użytkownika PO POLSKU, opierając się WYŁĄCZNIE na poniższym kontekście.
Na końcu lub przy konkretnych faktach podaj nazwę sekcji źródłowej (ŹRÓDŁO).
Jeśli w kontekście nie ma odpowiedzi, napisz uczciwie: "Nie znalazłem tej informacji w dokumentacji."

{context}

Pytanie użytkownika: {user_query}"""

    print(f"[4. Generowanie] Model: {LLM_MODEL}")
    t0 = time.time()
    res = client.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        keep_alive="15m",
        options={
            "temperature": 0.2,
            "repeat_penalty": 1.1,
            "num_ctx": 4096,
        },
    )
    print(f"[Gotowe] Generowanie: {time.time()-t0:.2f}s | Cały RAG: {time.time()-t_start:.2f}s\n")
    print("=" * 60)
    print(res.message.content)
    print("=" * 60)


if __name__ == "__main__":
    TEST_QUERY = "Jak wczytać dane EEG/MEG do obiektu Raw i sprawdzić informacje o kanałach?"
    run_rag_test(TEST_QUERY)
