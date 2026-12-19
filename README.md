# Before first run

### Backend (`mneapp`)
Run in PowerShell inside the `mneapp` folder:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install fastapi uvicorn sentence-transformers rank-bm25 numpy pydantic requests ollama
```

In `api.py`, temporarily change:
```python
os.environ["HF_HUB_OFFLINE"] = "1"
```
to:
```python
os.environ["HF_HUB_OFFLINE"] = "0"
```
After the first run (once the reranker model is cached locally), you can change it back to `"1"`.

### Frontend (`mne-rag-ui`)
Run in PowerShell inside the `mne-rag-ui` folder:
```powershell
npm install
```

### Ollama models
Pull an LLM and an embedding model. The app was tested with `qwen2.5:14b-instruct-q4_K_M` and `nomic-embed-text`, but works with other models as well (14B+ recommended for best results):
```powershell
ollama pull qwen2.5:14b-instruct-q4_K_M
ollama pull nomic-embed-text
```

---

# How to run

1. **Start Ollama** (in PowerShell):
```powershell
ollama serve
```

2. **Start the API** (in `mneapp` folder):
```powershell
.venv\Scripts\activate
uvicorn api:app --reload
```

3. **Start the frontend** (in `mne-rag-ui` folder):
```powershell
ng serve
```
