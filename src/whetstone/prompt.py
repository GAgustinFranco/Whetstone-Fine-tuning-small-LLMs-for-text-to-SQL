"""The single text-to-SQL prompt shared by training data, baselines, evaluation and the demo.

Prompts are stored as chat messages (not rendered text) so the files stay model-agnostic: the
base model's own chat template is applied by its tokenizer (for length filtering here, and by
TRL at training time).
"""

SYSTEM_PROMPT = (
    "You are a text-to-SQL assistant. Given a database schema and a question, reply with a "
    "single SQL query that answers the question. Reply with the SQL only, no explanation."
)

Message = dict[str, str]


def build_prompt(schema: str, question: str) -> list[Message]:
    """System + user messages for one question over a serialized (CREATE TABLE) schema."""
    user = f"Database schema:\n{schema}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_completion(sql: str) -> list[Message]:
    """The assistant turn the model is trained to produce."""
    return [{"role": "assistant", "content": sql}]
