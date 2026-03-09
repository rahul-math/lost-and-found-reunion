import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile

from lost_found_reunion.schemas import MultiModalSearchRequest, TextSearchRequest
from lost_found_reunion.search.engine import SearchEngine

app = FastAPI(title="Lost & Found Reunion API", version="1.0.0")
engine: Optional[SearchEngine] = None


@app.on_event("startup")
def startup() -> None:
    global engine
    engine = SearchEngine()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search/text")
def search_text(payload: TextSearchRequest) -> dict:
    assert engine is not None
    results = engine.search_text(query=payload.query, top_k=payload.top_k)
    return {"results": [r.model_dump() for r in results]}


@app.post("/search/multimodal")
async def search_multimodal(
    query: str = Form(default=""),
    top_k: int = Form(default=5),
    image: UploadFile | None = File(default=None),
) -> dict:
    assert engine is not None
    image_path = None
    if image is not None:
        suffix = Path(image.filename or "query.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await image.read())
            image_path = tmp.name

    payload = MultiModalSearchRequest(query=query or None, top_k=top_k)
    results = engine.search_multimodal(query_text=payload.query, image_path=image_path, top_k=payload.top_k)
    return {"results": [r.model_dump() for r in results]}

