from pydantic import BaseModel, Field
from typing import List

class CommentInput(BaseModel):
    text: str = Field(..., min_length=1)

class BatchInput(BaseModel):
    comments: List[str] = Field(..., min_items=1)

class SentimentResult(BaseModel):
    text: str
    sentiment: str
    label: int
    confidence: float

class BatchOutput(BaseModel):
    results: List[SentimentResult]
    statistics: dict