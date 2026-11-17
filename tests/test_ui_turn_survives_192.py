"""Exercise the real UI route with TestClient and an in-process ASGI transport."""
import asyncio
import gc
import json
import threading
import weakref
from unittest.mock import Mock

import pytest
from starlette.requests import ClientDisconnect, Request

from src.core import staging_mixin, turn_metrics
from src.ui import routes
from tests.test_ui_routes import _MockOrchestrator, _parse_sse, client, ui_app


AUTH = {"X-Cortex-Key": "test-key-xyz"}
QUESTION = "Pode explicar este exemplo?"
REPLY = "Primeira parte. Última parte."


class SlowReply(_MockOrchestrator, staging_mixin.StagingMixin):
    def __init__(self, tmp_path, staged):
        super().__init__()
        self.release = threading.Event()
        self.withdrawn = threading.Event()
        self.delivery = None
        self.staged = staged
        self._PENDING_ACTION_FILE = str(tmp_path / "pending.json")

    def set_turn_delivery(self, delivery):
        if delivery is not None:
            self.delivery = delivery
        super().set_turn_delivery(delivery)

    def process_stream(self, *args, **kwargs):
        turn_metrics.add(21, 7)
        yield "Primeira parte. ", False, None, "pt"
        assert self.release.wait(5)
        if self.staged:
            self._pending_action = {"type": "create_reminder", "args": {}}
            self._persist_pending_action()
            self._watch_delivery()
        yield "", False, None, "pt"
        yield "Última parte.", True, "OFFLINE", "pt"

    def withdraw_pending(self, by):
        removed = super().withdraw_pending(by)
        if removed:
            self.withdrawn.set()
        return removed


@pytest.fixture
def turn_case(client, monkeypatch):
    cid = client.post("/ui/conversations", headers=AUTH, json={}).json()["id"]
    saved = threading.Event()
    append = routes.chat_store.append_turn

    def persist(**fields):
        turn = append(**fields)
        saved.set()
        return turn

    record = Mock(side_effect=persist)
    monkeypatch.setattr(routes.chat_store, "append_turn", record)
    return cid, saved, record


def history(client, cid):
    return client.get(f"/ui/conversations/{cid}", headers=AUTH).json()["turns"]


def assert_full_turn(turn):
    assert (turn["user"], turn["reply"], turn["status_mode"]) == (QUESTION, REPLY, "OFFLINE")
    assert turn["source"] == "ui"
    assert turn["asked_ts"] <= turn["ts"]
    assert turn["usage"] == {
        "calls": 1, "prompt_eval_count": 21, "eval_count": 7, "models": [], "online": [],
    }
    assert isinstance(turn["latency_ms"], int) and turn["latency_ms"] >= 0


async def drop_transport(app, cid, spec):
    """Drop an open response while send() has its first token.

    TestClient buffers the entire response. Drive the real ASGI app so
    Starlette sees Uvicorn's disconnect message or the newer send failure.
    """
    body = json.dumps({"text": QUESTION, "conversation_id": cid}).encode()
    token_seen = asyncio.Event()
    frames = []
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body}
        await token_seen.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] != "http.response.body":
            assert message["status"] == 200
            return
        frames.extend(_parse_sse(message["body"].decode()))
        if frames[-1]["type"] == "token":
            token_seen.set()
            if spec == "2.4":
                raise BrokenPipeError
            await asyncio.Future()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": spec},
        "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/ui/chat/stream", "query_string": b"",
        "headers": [(b"x-cortex-key", b"test-key-xyz"), (b"content-type", b"application/json")],
    }
    try:
        await asyncio.wait_for(app(scope, receive, send), 5)
    except ClientDisconnect:
        assert spec == "2.4"
    assert [frame["type"] for frame in frames] == ["turn", "status", "token"]
    return frames[0]["id"]


@pytest.mark.parametrize("spec,staged", [("2.3", False), ("2.4", True)])
def test_asgi_disconnect_saves_and_releases_feed(
    spec, staged, client, ui_app, tmp_path, monkeypatch, turn_case,
):
    cid, saved, append = turn_case
    orch = SlowReply(tmp_path, staged)
    ui_app.state.orchestrator = orch
    monkeypatch.setattr(staging_mixin, "UNDELIVERED_GRACE_S", 0.05)
    original_response, original_deque = routes.StreamingResponse, routes.deque
    refs = {}

    def capture_response(content, **kwargs):
        refs["iterator"] = weakref.ref(content)
        return original_response(content, **kwargs)

    def capture_feed(**kwargs):
        frames = original_deque(**kwargs)
        refs["feed"] = weakref.ref(frames)
        return frames

    monkeypatch.setattr(routes, "StreamingResponse", capture_response)
    monkeypatch.setattr(routes, "deque", capture_feed)
    try:
        turn_id = asyncio.run(drop_transport(ui_app, cid, spec))
        assert not orch.delivery.cancelled.is_set()
        assert history(client, cid) == []
        assert client.get("/ui/chat/active").status_code == 401
        active = client.get("/ui/chat/active", headers=AUTH)
        assert active.headers["cache-control"] == "no-store"
        assert active.json() == {"running": True, "conversation_ids": [cid]}
        feed = refs["feed"]()
        assert feed is not None and feed.maxlen == 512 and not feed
        del feed
        gc.collect()
        assert refs["iterator"]() is None
    finally:
        orch.release.set()
    assert saved.wait(5)
    turns = history(client, cid)
    assert len(turns) == append.call_count == 1
    assert turns[0]["id"] == turn_id
    assert_full_turn(turns[0])
    assert not orch.delivery.taken.is_set()
    if staged:
        assert orch.withdrawn.wait(5)
        assert orch._read_pending_raw() is None
    assert client.get("/ui/chat/active", headers=AUTH).json() == {
        "running": False, "conversation_ids": [],
    }
    gc.collect()
    assert refs["feed"]() is None


def test_suspended_iterator_does_not_own_the_save(client, ui_app, tmp_path, monkeypatch, turn_case):
    cid, saved, append = turn_case
    orch = SlowReply(tmp_path, staged=False)
    ui_app.state.orchestrator = orch
    monkeypatch.setattr(routes, "StreamingResponse", lambda content, **kwargs: content)
    request = Request({"type": "http", "app": ui_app, "headers": [(b"x-cortex-key", b"test-key-xyz")]})
    frames = routes.ui_chat_stream(routes.ChatPayload(text=QUESTION, conversation_id=cid), request)
    try:
        for kind in ("turn", "status", "token"):
            assert _parse_sse(next(frames))[0]["type"] == kind
        orch.release.set()
        assert saved.wait(5)
        turn, = history(client, cid)
        assert_full_turn(turn)
        assert not orch.delivery.cancelled.is_set() and not orch.delivery.taken.is_set()
        # If this reader does resume, the terminal frame uses the same receipt.
        assert _parse_sse("".join(frames))[-1] == {"type": "final", "turn": turn}
        assert append.call_count == 1 and orch.delivery.taken.is_set()
    finally:
        orch.release.set()
        frames.close()


def test_explicit_stop_before_reply_keeps_stopped_receipt(client, ui_app, turn_case, monkeypatch):
    cid, saved, append = turn_case
    entered, release = threading.Event(), threading.Event()

    def stream(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        yield "Nunca exibida", True, "OFFLINE", "pt"

    monkeypatch.setattr(ui_app.state.orchestrator, "process_stream", stream)
    result = []
    consumer = threading.Thread(target=lambda: result.append(client.post(
        "/ui/chat/stream", headers=AUTH, json={
            "text": QUESTION, "language": "pt", "conversation_id": cid,
        })))
    consumer.start()
    try:
        assert entered.wait(5)
        with routes._active_turns_lock:
            turn_id, = routes._active_turns
        assert client.post("/ui/chat/cancel", headers=AUTH, json={"id": turn_id}).json() == {
            "cancelled": True,
        }
    finally:
        release.set()
        consumer.join(5)
    assert not consumer.is_alive() and saved.is_set()
    turn, = history(client, cid)
    assert turn["reply"] == "— parado —" and turn["status_mode"] == "AGENT_ACTION_CANCELLED"
    assert _parse_sse(result[0].text)[-1] == {"type": "final", "turn": turn}
    assert append.call_count == 1
