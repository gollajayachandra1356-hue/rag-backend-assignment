def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
    """
    Simple word-based chunking.
    For big documents, text will be split into smaller chunks.
    """

    words = text.split()

    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)

        start = end - overlap

        if start < 0:
            start = 0

    return chunks