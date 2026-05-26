class ConversationMemory:
    def __init__(self):
        self.sessions = {}

    def get_history(self, session_id: str) -> list[dict]:
        return self.sessions.get(session_id, [])

    def add_message(self, session_id: str, user_message: str, assistant_reply: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []

        self.sessions[session_id].append({
            "user": user_message,
            "assistant": assistant_reply
        })

        # Keep only last 5 message pairs
        self.sessions[session_id] = self.sessions[session_id][-5:]

    def format_history(self, session_id: str) -> str:
        history = self.get_history(session_id)

        if not history:
            return "No previous conversation."

        formatted = []

        for item in history:
            formatted.append(f"User: {item['user']}")
            formatted.append(f"Assistant: {item['assistant']}")

        return "\n".join(formatted)


conversation_memory = ConversationMemory()