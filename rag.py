from backend.config import settings
from backend.vector_store import vector_store
from backend.memory import conversation_memory
from backend.llm import llm_service


class RAGService:
    def build_prompt(self, context: str, history: str, question: str) -> str:
        return f"""
You are a helpful AI assistant.

Use ONLY the provided context to answer the user question.
If the answer is not available in the context, say:
"I could not find enough information in the knowledge base to answer this question."

Do not make up answers.

Context:
{context}

Conversation History:
{history}

User Question:
{question}

Answer:
"""

    def answer_question(self, session_id: str, user_message: str) -> dict:
        """
        Main RAG flow:
        1. Retrieve relevant chunks
        2. Check similarity threshold
        3. Build prompt
        4. Send to LLM
        5. Save conversation history
        """

        retrieved_chunks = vector_store.search(
            query=user_message,
            top_k=settings.TOP_K
        )

        if not retrieved_chunks:
            fallback = "I could not find enough information in the knowledge base to answer this question."

            conversation_memory.add_message(
                session_id=session_id,
                user_message=user_message,
                assistant_reply=fallback
            )

            return {
                "reply": fallback,
                "tokensUsed": 0,
                "retrievedChunks": 0,
                "chunks": []
            }

        best_score = retrieved_chunks[0]["score"]

        print("Similarity Scores:")
        for chunk in retrieved_chunks:
            print(chunk["title"], chunk["score"])

        if best_score < settings.SIMILARITY_THRESHOLD:
            fallback = "I could not find enough information in the knowledge base to answer this question."

            conversation_memory.add_message(
                session_id=session_id,
                user_message=user_message,
                assistant_reply=fallback
            )

            return {
                "reply": fallback,
                "tokensUsed": 0,
                "retrievedChunks": len(retrieved_chunks),
                "chunks": retrieved_chunks
            }

        context = "\n\n".join(
            [
                f"Title: {chunk['title']}\nContent: {chunk['content']}"
                for chunk in retrieved_chunks
            ]
        )

        history = conversation_memory.format_history(session_id)

        prompt = self.build_prompt(
            context=context,
            history=history,
            question=user_message
        )

        llm_result = llm_service.generate_answer(prompt)

        reply = llm_result["answer"]

        conversation_memory.add_message(
            session_id=session_id,
            user_message=user_message,
            assistant_reply=reply
        )

        return {
            "reply": reply,
            "tokensUsed": llm_result["tokens_used"],
            "retrievedChunks": len(retrieved_chunks),
            "chunks": retrieved_chunks
        }


rag_service = RAGService()