from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.models import ChatRequest, ChatResponse, HealthResponse
from backend.vector_store import vector_store
from backend.rag import rag_service


app = FastAPI(
    title="GenAI Assistant with RAG - Backend",
    description="Production-style RAG backend using FastAPI, embeddings, vector search, and Gemini LLM.",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    try:
        vector_store.build_index("docs.json")
    except Exception as error:
        print(f"Error while building vector index: {str(error)}")


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "GenAI RAG Backend is running",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest):
    try:
        if not request.message.strip():
            raise HTTPException(
                status_code=400,
                detail="Message field is required"
            )

        if not request.sessionId.strip():
            raise HTTPException(
                status_code=400,
                detail="sessionId field is required"
            )

        result = rag_service.answer_question(
            session_id=request.sessionId,
            user_message=request.message
        )

        return result

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(error)}"
        )