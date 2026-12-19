import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import networkx as nx
import numpy as np
import ollama
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# === KONFIGURACJA ===
GRAPH_PATH = "mne_semantic_graph.json"
TUTORIALS_PATH = "mne_tutorials.json"
EMBEDDINGS_PATH = "mne_node_embeddings.npz"

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:14b-instruct-q4_K_M"
RERANKER_MODEL = "BAAI/bge-reranker-base"

client = ollama.Client()

# Kontener na dane ładowane raz przy starcie serwera
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Ładuję dane RAG...")
    with open(GRAPH_PATH, "r", encoding="utf-8") as f:
        raw_graph = json.load(f)

    with open(TUTORIALS_PATH, "r", encoding="utf-8") as f:
        raw_tutorials = json.load(f)

    sections_map = {}
    for category in raw_tutorials:
        for tut in category["data"]:
            for sec in tut["data"]:
                text = sec.get("text", "").strip()
                if len(text) >= 50:
                    sec_id = f"{tut['name']} :: {sec['name']}"
                    sections_map[sec_id] = text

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

    sec_ids = list(sections_map.keys())
    bm25_corpus = [f"{sid} {sections_map[sid]}".lower().split() for sid in sec_ids]
    bm25 = BM25Okapi(bm25_corpus)

    emb_data = np.load(EMBEDDINGS_PATH, allow_pickle=True)
    loaded_node_ids = [str(n) for n in emb_data["node_ids"]]
    loaded_matrix = emb_data["embeddings"].astype(np.float32)

    valid_indices = [i for i, n in enumerate(loaded_node_ids) if n in raw_graph["nodes"]]
    node_names = [loaded_node_ids[i] for i in valid_indices]
    node_matrix = loaded_matrix[valid_indices]
    node_matrix /= np.linalg.norm(node_matrix, axis=1, keepdims=True) + 1e-10

    print("Ładuję reranker na CPU...")
    reranker = CrossEncoder(RERANKER_MODEL, device="cpu")

    state.update({
        "raw_graph": raw_graph,
        "sections_map": sections_map,
        "G": G,
        "sec_ids": sec_ids,
        "bm25": bm25,
        "node_names": node_names,
        "node_matrix": node_matrix,
        "reranker": reranker,
    })
    print("API gotowe!")
    yield
    state.clear()


app = FastAPI(title="MNE-Python Graph RAG API", lifespan=lifespan)

# CORS dla lokalnego Angulara (domyślnie localhost:4200)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# === MODELE REQUEST / RESPONSE ===
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    query: str
    history: list[ChatMessage] = []
    top_k: int = 15
    top_n: int = 4


class AskResponse(BaseModel):
    answer: str
    en_query: str
    sources: list[str]
    graph_facts: list[str]
    elapsed_seconds: float


# === FUNKCJE RAG ===
def rewrite_query_pl_to_en(user_query: str, history: list[ChatMessage]) -> str:
    history_text = ""
    if history:
        lines = []
        for msg in history[-4:]:  # maksymalnie 2 pary (4 wiadomości)
            role_label = "Użytkownik" if msg.role == "user" else "Asystent"
            content_short = msg.content[:400].replace("\n", " ")
            lines.append(f"{role_label}: {content_short}")
        history_text = "Historia rozmowy:\n" + "\n".join(lines) + "\n\n"

    prompt = f"""Na podstawie historii rozmowy (jeśli jest) oraz nowego pytania użytkownika, sformułuj jedno samodzielne, krótkie angielskie zapytanie wyszukiwania (search query) używające terminów biblioteki MNE-Python (EEG/MEG).
Jeśli pytanie nawiązuje do poprzedniej odpowiedzi (np. "a jak to zrobić dla..."), rozwiń je tak, aby było zrozumiałe bez kontekstu.
Zwróć TYLKO samo zapytanie po angielsku, bez żadnego komentarza.

{history_text}Nowe pytanie: {user_query}"""

    res = client.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        keep_alive="15m",
        options={"temperature": 0.0, "num_predict": 40},
    )
    return res.message.content.strip()


def hybrid_search_rrf(en_query: str, top_k: int = 15, k_rrf: int = 60):
    bm25 = state["bm25"]
    sec_ids = state["sec_ids"]
    node_matrix = state["node_matrix"]
    node_names = state["node_names"]
    raw_graph = state["raw_graph"]
    sections_map = state["sections_map"]
    G = state["G"]

    tokens = en_query.lower().split()
    bm25_scores = bm25.get_scores(tokens)
    bm25_top_idx = np.argsort(bm25_scores)[::-1][:top_k]
    bm25_ranked = [sec_ids[i] for i in bm25_top_idx if bm25_scores[i] > 0]

    q_emb = np.array(
        client.embed(model=EMBED_MODEL, input=en_query).embeddings[0],
        dtype=np.float32,
    )
    q_emb /= np.linalg.norm(q_emb) + 1e-10
    sims = node_matrix @ q_emb
    top_node_idx = np.argsort(sims)[::-1][:8]
    matched_nodes = [node_names[i] for i in top_node_idx]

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

    rrf_scores = {}
    for rank, sid in enumerate(bm25_ranked):
        rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (k_rrf + rank + 1)
    for rank, sid in enumerate(graph_ranked):
        rrf_scores[sid] = rrf_scores.get(sid, 0.0) + 1.0 / (k_rrf + rank + 1)

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    candidate_secs = [sid for sid, _ in fused]
    return candidate_secs, graph_facts[:12]


def rerank_sections(query: str, candidate_sec_ids: list[str], top_n: int = 4) -> list[str]:
    if not candidate_sec_ids:
        return []
    sections_map = state["sections_map"]
    reranker = state["reranker"]
    pairs = [(query, sections_map[sid][:1500]) for sid in candidate_sec_ids]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidate_sec_ids, scores), key=lambda x: x[1], reverse=True)
    return [sid for sid, _ in ranked[:top_n]]


# === ENDPOINTY ===
@app.get("/health")
def health():
    return {"status": "ok", "model": LLM_MODEL}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Pytanie nie może być puste.")

    # Twardy limit: maksymalnie 2 ostatnie pary (4 wiadomości)
    recent_history = req.history[-4:]

    t_start = time.time()
    en_query = rewrite_query_pl_to_en(query, recent_history)
    candidates, graph_facts = hybrid_search_rrf(en_query, top_k=req.top_k)
    top_secs = rerank_sections(en_query, candidates, top_n=req.top_n)

    sections_map = state["sections_map"]
    context_parts = []
    if graph_facts:
        context_parts.append("=== POWIĄZANE RELACJE Z GRAFU ===\n" + "\n".join(graph_facts))
    for sid in top_secs:
        context_parts.append(f"=== ŹRÓDŁO: {sid} ===\n{sections_map[sid][:2000]}")
    context = "\n\n".join(context_parts)

    system_prompt = """Jesteś ekspertem biblioteki MNE-Python (analiza sygnałów EEG/MEG).
Odpowiadaj na pytania użytkownika naturalną, poprawną polszczyzną, opierając się WYŁĄCZNIE na dostarczonym kontekście z dokumentacji oraz historii rozmowy.

Zasady odpowiedzi:
1. Terminologia: Używaj poprawnej polskiej terminologii EEG/MEG i unikaj dosłownych kalk z języka angielskiego (np. pisz „dane ciągłe” zamiast „nieskalowane”, „bodźce/zdarzenia” zamiast „wyzwolenia”, „kanały pomocnicze/zewnętrzne” zamiast „eksterne”, „specjalnie” zamiast „specyficznie”). Nazwy klas, funkcji i parametrów (np. Raw, Epochs, Evoked, tmin, picks) zostawiaj w oryginale.
2. Kompletność i poprawność kodu Python:
   - Zawsze dołączaj WSZYSTKIE użyte importy na początku skryptu (np. `import mne`, `import numpy as np`, `import matplotlib.pyplot as plt`).
   - Zwracaj uwagę na wymiary (shape) tablic zwracanych przez MNE przed ich dalszym przetwarzaniem lub rysowaniem (np. dla `Epochs` metoda `get_data()` zwraca tablicę 3D: `(n_epochs, n_channels, n_freqs/n_times)` — przed rysowaniem per kanał uśrednij ją po epokach przez `.mean(axis=0)`).
   - Pamiętaj o wymogu wczytania danych do pamięci (`preload=True` lub `raw.load_data()`) przed operacjami modyfikującymi sygnał (np. filtrowaniem, ICA, zmianą referencji).
   - Preferuj nowoczesne metody API z dostarczonego kontekstu (np. `compute_psd()` zamiast przestarzałych funkcji typu `psd_welch`).
   - Preferuj wbudowane metody wizualizacji MNE (np. `.plot()`) zamiast pisania rozbudowanych pętli w `matplotlib`, jeśli kontekst nie wymaga inaczej.
3. Brak powtórzeń i zwięzłość: Pisz konkretnie i bez lania wody. Nie powtarzaj tej samej definicji czy zdania w kilku akapitach.
4. Bez sekcji źródeł: NIE dopisuj w treści odpowiedzi nazw sekcji źródłowych ani nagłówków typu „ŹRÓDŁO:” — źródła są wyświetlane automatycznie przez interfejs aplikacji.
5. Odporność na halucynacje: Jeśli w dostarczonym kontekście nie ma odpowiedzi lub użytkownik pyta o nieistniejącą funkcję w MNE-Python, nie zgaduj i nie wymyślaj nazw — napisz uczciwie: „Nie znalazłem tej informacji w dokumentacji.”"""




    messages = [{"role": "system", "content": system_prompt}]

    # Dodajemy historię (ostatnie 2 pary)
    for msg in recent_history:
        content = msg.content[:1000] if msg.role == "assistant" else msg.content
        messages.append({"role": msg.role, "content": content})

    # Bieżące pytanie z kontekstem z RAG-a
    user_message_with_context = f"""Kontekst z dokumentacji:
{context}

Pytanie użytkownika: {query}"""
    messages.append({"role": "user", "content": user_message_with_context})

    res = client.chat(
        model=LLM_MODEL,
        messages=messages,
        keep_alive="15m",
        options={
            "temperature": 0.2,
            "repeat_penalty": 1.1,
            "num_ctx": 4096,
        },
    )

    return AskResponse(
        answer=res.message.content,
        en_query=en_query,
        sources=top_secs,
        graph_facts=graph_facts,
        elapsed_seconds=round(time.time() - t_start, 2),
    )
