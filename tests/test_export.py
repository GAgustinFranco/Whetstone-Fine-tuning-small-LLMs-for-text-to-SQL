"""Export and parity on SYNTHETIC fixtures only.

The adapter is random (tiny 1-layer model), the SQLite database and eval items are made up and
the "GGUF" replies come from a fake Ollama: none of these numbers are results.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from whetstone import export
from whetstone.evaluate import EvalCase, SqliteExecutor
from whetstone.export import (
    ParityItem,
    ParitySettings,
    merge_adapter,
    ollama_client,
    parity_items,
    render_modelfile,
    sample_cases,
    summarize,
)
from whetstone.prompt import SYSTEM_PROMPT

SYNTHETIC = "SYNTHETIC TEST FIXTURE, not a result"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def database_dir(tmp_path: Path) -> Path:
    """Spider layout: <dir>/shop/shop.sqlite with a 3-row table."""
    db = tmp_path / "db" / "shop" / "shop.sqlite"
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE singer (name TEXT, age INT)")
        conn.executemany("INSERT INTO singer VALUES (?, ?)", [("a", 19), ("b", 25), ("c", 30)])
    return tmp_path / "db"


def _make_adapter(tiny_model: Path, out: Path) -> Any:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(tiny_model)
    config = LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False
    )
    model: Any = get_peft_model(base, config)  # random A and B: the merge changes the weights
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(tiny_model).save_pretrained(out)
    return model


def test_merge_matches_adapter_logits(tiny_model: Path, tmp_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    peft_model = _make_adapter(tiny_model, tmp_path / "adapter")
    merged_dir = merge_adapter(tmp_path / "adapter", tmp_path / "merged", dtype="float32")

    merged = AutoModelForCausalLM.from_pretrained(merged_dir)
    base = AutoModelForCausalLM.from_pretrained(tiny_model)
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.no_grad():
        want = peft_model(ids).logits
        got = merged(ids).logits
        plain = base(ids).logits
    assert torch.allclose(got, want, atol=1e-5)
    assert not torch.allclose(got, plain, atol=1e-5)  # the adapter really was folded in
    assert not any("lora" in k for k in merged.state_dict())
    assert (merged_dir / "tokenizer.json").is_file()
    assert not (merged_dir / "adapter_config.json").exists()


def test_modelfile_has_prompt_template_and_greedy_decoding() -> None:
    text = render_modelfile("dir/whetstone-sql-q8_0.gguf")
    assert "FROM ./whetstone-sql-q8_0.gguf" in text
    assert f'SYSTEM """{SYSTEM_PROMPT}"""' in text
    assert "PARAMETER temperature 0" in text
    assert 'PARAMETER stop "<|im_end|>"' in text
    assert '<|im_start|>assistant\n"""' in text  # generation prompt, like the HF template


def test_committed_modelfile_is_up_to_date() -> None:
    committed = (ROOT / "ollama" / "Modelfile").read_text(encoding="utf-8")
    assert committed == render_modelfile(), (
        "re-run: whetstone.export modelfile --out ollama/Modelfile"
    )


def test_sample_cases_is_seeded_and_keeps_file_order() -> None:
    cases = [EvalCase(id=str(i), db_id="shop", question=SYNTHETIC, sql="x") for i in range(20)]
    a, b = sample_cases(cases, 5, seed=3), sample_cases(cases, 5, seed=3)
    assert a == b and len(a) == 5
    assert [int(c.id) for c in a] == sorted(int(c.id) for c in a)
    assert sample_cases(cases, 50, seed=3) == cases


def test_parity_items_and_summary(database_dir: Path) -> None:
    gold = "SELECT name FROM singer WHERE age > 20"
    cases = [
        EvalCase(id=str(i), db_id="shop", question=f"{SYNTHETIC} {i}", sql=gold) for i in range(4)
    ]
    hf = [gold, gold, gold, "SELECT name FROM singer"]
    gguf = [
        gold,  # same SQL
        "select name   from singer where age >= 21",  # other SQL, same rows
        "SELECT nope FROM singer",  # invalid
        "SELECT name FROM singer",  # same wrong SQL
    ]
    ex = SqliteExecutor(database_dir, timeout_s=5)
    items = parity_items(cases, hf, gguf, ex)
    ex.close()
    assert [it.same_sql for it in items] == [True, False, False, True]
    assert [it.same_result for it in items] == [True, True, False, True]
    assert [it.hf_correct for it in items] == [True, True, True, False]
    assert [it.gguf_correct for it in items] == [True, True, False, False]

    s = ParitySettings(
        hf_model=SYNTHETIC, ollama_model="fake", eval_file=SYNTHETIC, engine="sqlite",
        bootstrap_samples=200,
    )  # fmt: skip
    summary = summarize(items, s)
    assert summary.n_items == 4
    assert summary.same_result.value == 0.75
    assert summary.ex_hf.value == 0.75 and summary.ex_gguf.value == 0.5
    assert summary.ex_diff.value == -0.25
    assert summary.ex_diff.ci_low is not None and summary.ex_diff.ci_low <= -0.25


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        pass


@pytest.mark.parametrize("mode", ["raw", "chat"])
def test_ollama_client_requests(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []

    def fake_urlopen(request: Any, timeout: float) -> _Response:
        sent.append((request.full_url, json.loads(request.data)))
        return _Response({"response": "SELECT 1", "message": {"content": "SELECT 2"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = ollama_client("http://ollama:11434/", "whetstone-sql", mode, max_new_tokens=64)  # type: ignore[arg-type]
    messages = [{"role": "user", "content": SYNTHETIC}]
    reply = client(messages, "<rendered prompt>")
    url, body = sent[0]
    assert body["options"] == {"temperature": 0, "seed": 0, "num_predict": 64}
    assert body["stream"] is False
    if mode == "raw":
        assert url == "http://ollama:11434/api/generate" and reply == "SELECT 1"
        assert body["raw"] is True and body["prompt"] == "<rendered prompt>"
    else:
        assert url == "http://ollama:11434/api/chat" and reply == "SELECT 2"
        assert body["messages"] == messages


def test_parity_cli_end_to_end(
    tiny_model: Path, database_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eval_file = tmp_path / "eval.json"
    items = [
        {"db_id": "shop", "question": f"{SYNTHETIC} {i}", "query": "SELECT name FROM singer"}
        for i in range(3)
    ]
    eval_file.write_text(json.dumps(items), encoding="utf-8")
    gguf = tmp_path / "fake.gguf"
    gguf.write_bytes(b"not a real gguf")

    def fake_client(url: str, model: str, mode: str, *, max_new_tokens: int) -> Any:
        return lambda messages, text: "```sql\nSELECT name FROM singer;\n```"

    monkeypatch.setattr(export, "ollama_client", fake_client)
    out = tmp_path / "results" / "parity.json"
    export.main(
        [
            "parity", "--hf-model", str(tiny_model), "--ollama-model", "fake", "--gguf", str(gguf),
            "--engine", "sqlite", "--database-dir", str(database_dir),
            "--eval-file", str(eval_file), "--sample", "2", "--max-new-tokens", "4",
            "--device", "cpu", "--out", str(out),
        ]
    )  # fmt: skip
    data = json.loads(out.read_text(encoding="utf-8"))
    assert (
        data["settings"]["gguf_file"] == "fake.gguf" and len(data["settings"]["gguf_sha256"]) == 64
    )
    assert data["summary"]["n_items"] == 2 and data["summary"]["ex_gguf"]["value"] == 1.0
    assert all(
        ParityItem.model_validate(it).gguf_sql == "SELECT name FROM singer" for it in data["items"]
    )
    assert "metadata" in data
