import json
from pathlib import Path

import pytest

from kculture_vqa_eval.data import Item, load_items
from kculture_vqa_eval.evaluate import run
from kculture_vqa_eval.extract import extract_letter
from kculture_vqa_eval.prompts import SHIFTS, build_prompt, rotate
from kculture_vqa_eval.report import accuracy_table, paired_delta

ITEM = Item(qid="7", question="무엇을 먹었나?", options=("떡", "밥", "국", "김치"), answer="C",
            dialogue="A: 배고파\nB: 국 먹자", story_type="single_event", category="Food and Drinks", image_path=None)


def test_rotate_moves_gold_and_covers_every_position():
    golds = []
    for s in SHIFTS:
        opts, gold = rotate(ITEM, s)
        assert sorted(opts) == sorted(ITEM.options)
        assert opts["ABCD".index(gold)] == "국"
        golds.append(gold)
    assert sorted(golds) == list("ABCD")
    assert rotate(ITEM, 1) == (["밥", "국", "김치", "떡"], "B")


def test_dialogue_prompt_matches_original_format():
    prompt, gold = build_prompt(ITEM, "dialogue", 0)
    assert gold == "C"
    assert prompt == (
        "주어진 대화문을 천천히 읽고, 질문에 대한 적절한 정답을 A, B, C, D 중에 골라 알파벳 하나로 답하시오.\n\n"
        "대화문:\nA: 배고파\nB: 국 먹자\n질문: 무엇을 먹었나?\n선택지:\nA. 떡\nB. 밥\nC. 국\nD. 김치\n정답:"
    )


def test_image_dialogue_prompt_and_empty_dialogue():
    empty = Item(**{**ITEM.__dict__, "dialogue": ""})
    prompt, _ = build_prompt(empty, "image_dialogue", 0)
    assert prompt.startswith("아래 한국 문화 시나리오 이미지와 대화문을 함께 참고하고,")
    assert "대화문:\n\n질문:" in prompt  # empty dialogue keeps the section, as in the original runs


def test_question_only_has_no_dialogue():
    prompt, _ = build_prompt(ITEM, "question", 0)
    assert "대화문" not in prompt and "배고파" not in prompt


def test_unknown_condition():
    with pytest.raises(ValueError):
        build_prompt(ITEM, "nope", 0)


@pytest.mark.parametrize("text,expected", [
    ("B", "B"), (" C.", "C"), ("(D) 김치", "D"), ("정답: A", "A"), ("정답은 B입니다", "B"),
    ("<think>A or B</think>D", "D"), ("모르겠습니다", None), ("", None), (None, None),
])
def test_extract_letter(text, expected):
    assert extract_letter(text) == expected


def test_load_items_from_local_dir(tmp_path: Path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "qid_0007.png").write_bytes(b"png")
    row = {"file_name": "images/qid_0007.png", "qid": 7, "question": "q", "A": "a", "B": "b", "C": "c", "D": "d",
           "answer": "A", "dialogue": "", "story_type": "single_event", "category": "x"}
    (tmp_path / "metadata.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    [item] = load_items(str(tmp_path))
    assert item.qid == "7" and item.options == ("a", "b", "c", "d") and item.image_path.exists()


def test_run_scores_resumes_and_keeps_invalid(tmp_path: Path):
    out = tmp_path / "r.jsonl"
    calls = []

    def fake(prompt, image):
        calls.append(prompt)
        return "C" if "C. 국" in prompt else "잘 모르겠어요"  # correct only on shift 0

    assert run([ITEM], fake, "fake", out, ["dialogue"], workers=1, progress=False) == 4
    assert run([ITEM], fake, "fake", out, ["dialogue"], workers=1, progress=False) == 0  # resumed
    assert len(calls) == 4
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert sum(r["correct"] for r in rows) == 1 and sum(r["invalid"] for r in rows) == 3


def test_image_condition_requires_image(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        run([ITEM], lambda p, i: "A", "m", tmp_path / "r.jsonl", ["image_dialogue"], progress=False)


def _rows(model, cond, per_qid):
    return [{"model": model, "condition": cond, "qid": q, "shift": s, "story_type": "single_event",
             "correct": s < k, "invalid": False} for q, k in per_qid.items() for s in SHIFTS]


def test_report_accuracy_and_paired_delta():
    rows = _rows("m", "image_dialogue", {"1": 4, "2": 2}) + _rows("m", "dialogue", {"1": 2, "2": 2})
    table = {(r["condition"], r["group"]): r["accuracy"] for r in accuracy_table(rows)}
    assert table[("image_dialogue", "overall")] == 0.75 and table[("dialogue", "overall")] == 0.5
    d = paired_delta(rows, "m", "image_dialogue", "dialogue", samples=2000, seed=1)
    assert d["delta"] == 0.25 and d["a_better_qids"] == 1 and d["tie_qids"] == 1
    assert d["ci95_low"] <= 0.25 <= d["ci95_high"]
    assert d == paired_delta(rows, "m", "image_dialogue", "dialogue", samples=2000, seed=1)  # deterministic


def test_backend_error_cancels_pending_and_keeps_finished_rows(tmp_path: Path):
    from kculture_vqa_eval.client import BackendError

    items = [Item(**{**ITEM.__dict__, "qid": str(i)}) for i in range(10)]  # 40 jobs
    calls = []

    def flaky(prompt, image):
        import time

        calls.append(prompt)
        time.sleep(0.05)  # like a real request: gives the runner time to cancel the rest
        if len(calls) == 3:
            raise BackendError("server down")
        return "C"

    out = tmp_path / "r.jsonl"
    with pytest.raises(BackendError):
        run(items, flaky, "m", out, ["dialogue"], workers=1, progress=False)
    assert len(calls) < 40  # pending requests were cancelled
    assert len(out.read_text().splitlines()) == len(calls) - 1  # every successful answer was saved

    saved = len(out.read_text().splitlines())
    assert run(items, lambda p, i: "C", "m", out, ["dialogue"], workers=1, progress=False) == 40 - saved
    assert len(out.read_text().splitlines()) == 40  # resume fills the rest


def _serve(port, status=200, body=None):
    import http.server
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            payload = json.dumps(body or {"choices": [{"message": {"content": "B"}}]}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_client_waits_for_server_that_starts_late():
    import threading

    from kculture_vqa_eval.client import ChatClient

    port = _free_port()
    servers = []
    timer = threading.Timer(1.5, lambda: servers.append(_serve(port)))
    timer.start()
    try:
        client = ChatClient("m", base_url=f"http://127.0.0.1:{port}/v1", server_wait=20)
        assert client.complete("hi") == "B"
    finally:
        timer.join()
        for s in servers:
            s.shutdown()


def test_client_gives_up_when_server_stays_down():
    import time

    from kculture_vqa_eval.client import BackendError, ChatClient

    client = ChatClient("m", base_url=f"http://127.0.0.1:{_free_port()}/v1", server_wait=1)
    t = time.monotonic()
    with pytest.raises(BackendError, match="unreachable"):
        client.complete("hi")
    assert time.monotonic() - t < 10


def test_client_fails_fast_on_4xx():
    from kculture_vqa_eval.client import BackendError, ChatClient

    port = _free_port()
    srv = _serve(port, status=404, body={"error": "model not found"})
    try:
        client = ChatClient("nope", base_url=f"http://127.0.0.1:{port}/v1", server_wait=60)
        with pytest.raises(BackendError, match="HTTP 404"):
            client.complete("hi")
    finally:
        srv.shutdown()
