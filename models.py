from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    sessionId: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class RetrievedChunk(BaseModel):
    title: str
    chunk_id: str
    content: str
    score: float


class ChatResponse(BaseModel):
    reply: str
    tokensUsed: int
    retrievedChunks: int
    chunks: list[RetrievedChunk]


class HealthResponse(BaseModel):
    status: str