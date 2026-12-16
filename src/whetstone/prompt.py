"""The single text-to-SQL prompt shared by training data, baselines, evaluation and the demo.

Prompts are stored as chat messages (not rendered text) so the files stay model-agnostic: the
base model's own chat template is applied by its tokenizer (for length filtering here, and by
TRL at training time).
"""

from collections.abc import Sequence

SYSTEM_PROMPT = (
    "You are a text-to-SQL assistant. Given a database schema and a question, reply with a "
    "single SQL query that answers the question. Reply with the SQL only, no explanation."
)

Message = dict[str, str]
# A few-shot demonstration: (user message content, SQL reply), taken from training records.
Shot = tuple[str, str]


def user_content(schema: str, question: str) -> str:
    return f"Database schema:\n{schema}\n\nQuestion: {question}"


def build_prompt(schema: str, question: str) -> list[Message]:
    """System + user messages for one question over a serialized (CREATE TABLE) schema."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content(schema, question)},
    ]


def build_few_shot_prompt(schema: str, question: str, shots: Sequence[Shot]) -> list[Message]:
    """The zero-shot prompt with demonstrations inserted as earlier user/assistant turns.

    With no shots this is exactly ``build_prompt``, so zero-shot and few-shot differ only in the
    demonstrations.
    """
    system, user = build_prompt(schema, question)
    turns: list[Message] = []
    for shot_user, shot_sql in shots:
        turns.append({"role": "user", "content": shot_user})
        turns.append({"role": "assistant", "content": shot_sql})
    return [system, *turns, user]


def build_completion(sql: str) -> list[Message]:
    """The assistant turn the model is trained to produce."""
    return [{"role": "assistant", "content": sql}]
