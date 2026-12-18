import json
import numpy as np
import ollama

MODEL_EMBED = "nomic-embed-text"
client = ollama.Client()

def build_node_embeddings(
    graph_json_path: str = "mne_semantic_graph.json",
    embeddings_out_path: str = "mne_node_embeddings.npz",
    batch_size: int = 128
):
    with open(graph_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    node_ids = list(data.get("nodes", {}).keys())
    if not node_ids:
        print("Graf nie zawiera żadnych węzłów. Przerywam.")
        return

    texts_to_embed = [
        f"{nid} ({data['nodes'][nid].get('type', 'Concept')})"
        for nid in node_ids
    ]

    all_embeddings = []
    total = len(texts_to_embed)
    print(f"Generowanie embeddingów lokalnie dla {total} węzłów (batch_size={batch_size})...")

    for i in range(0, total, batch_size):
        batch = texts_to_embed[i : i + batch_size]
        response = client.embed(
            model=MODEL_EMBED,
            input=batch,
            keep_alive="15m",
        )
        all_embeddings.extend(response.embeddings)
        done = min(i + batch_size, total)
        print(f"  -> Przetworzono {done}/{total} węzłów")

    matrix = np.array(all_embeddings, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix_normalized = matrix / norms

    np.savez(
        embeddings_out_path,
        node_ids=np.array(node_ids, dtype=object),
        embeddings=matrix_normalized
    )
    print(f"Gotowe! Zapisano indeks wektorowy do {embeddings_out_path} (kształt: {matrix_normalized.shape}).")

if __name__ == "__main__":
    build_node_embeddings()
