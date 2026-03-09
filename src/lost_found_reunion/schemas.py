from typing import Optional

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    item_id: str
    title: str
    category: str
    brand: Optional[str] = None
    price: float
    score: float = Field(ge=0.0, le=1.0)
    explanation: str
    image_path: Optional[str] = None


class TextSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=50)


class MultiModalSearchRequest(BaseModel):
    query: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=50)

