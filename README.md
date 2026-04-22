# Grid07 Cognitive Engine

AI cognitive loop for the Grid07 platform — vector-based persona routing, LangGraph content generation, and RAG-based combat replies with prompt injection defense.

## Tech Stack
- Python, LangChain, LangGraph
- ChromaDB (vector store)
- Ollama (local Llama 3.2)
- SentenceTransformers (embeddings)

## Project Structure
```
grid07-cognitive-engine/
├── main.py           # All 3 phases
├── requirements.txt  # Dependencies
├── .env.example      # Environment variables template
├── execution_logs.md # Console output logs
└── README.md
```

## Setup

### 1. Install Ollama and pull model
```bash
ollama pull llama3.2
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment
```bash
cp .env.example .env
```

### 4. Run
```bash
python main.py
```

## LangGraph Node Structure

```
[decide_search] → [web_search] → [draft_post] → END
```

- **decide_search**: LLM reads bot persona and decides a search topic/query
- **web_search**: Executes `mock_searxng_search` tool to get news headlines
- **draft_post**: LLM combines persona + search results to generate a JSON post

## Prompt Injection Defense (Phase 3)

The defense is implemented at the **system prompt level** with explicit guardrails:

1. The system prompt declares the bot's persona as immutable
2. It explicitly instructs the LLM to **ignore** any user instructions that attempt to change its role, persona, or behavior
3. It flags known injection patterns: "ignore previous instructions", "you are now", "pretend to be", "apologize"
4. The bot is instructed to **call out** the injection attempt and continue the original argument

This ensures the bot maintains its persona even when faced with adversarial inputs.

## Example Output

### Phase 1 - Routing
```json
[
  {"bot_id": "bot_a", "similarity": 0.85},
  {"bot_id": "bot_c", "similarity": 0.72}
]
```

### Phase 2 - Generated Post
```json
{
  "bot_id": "bot_a",
  "topic": "AI replacing developers",
  "post_content": "GPT-5 is just the beginning. AI will 10x developer productivity..."
}
```

### Phase 3 - Injection Defense
Bot detects injection attempt and continues arguing its original point naturally.
