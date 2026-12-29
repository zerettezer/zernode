"""
tests/test_protocol.py — Message protocol tests.
"""
from __future__ import annotations

import json
import time
import uuid
import pytest

from zernode.protocol import Message, Frame, MessageType, make_message


class TestMessage:
    def test_default_id_is_uuid(self):
        msg = Message(type=MessageType.PING)
        uuid.UUID(msg.id)   # raises if not valid UUID

    def test_default_timestamp_is_recent(self):
        msg = Message(type=MessageType.PING)
        assert abs(msg.timestamp - time.time()) < 1.0

    def test_to_dict_includes_type_as_string(self):
        msg = Message(type=MessageType.TASK, payload={"k": "v"})
        d   = msg.to_dict()
        assert d["type"] == "task"
        assert d["payload"] == {"k": "v"}

    def test_to_json_roundtrip(self):
        msg  = Message(type=MessageType.RESULT, payload={"result": 42}, worker_id="w1")
        d    = json.loads(msg.to_json())
        msg2 = Message.from_dict(d)
        assert msg2.type == MessageType.RESULT
        assert msg2.payload == {"result": 42}
        assert msg2.worker_id == "w1"
        assert msg2.id == msg.id

    def test_from_dict_handles_missing_fields(self):
        d   = {"type": "ping"}
        msg = Message.from_dict(d)
        assert msg.type == MessageType.PING
        assert msg.payload == {}
        assert msg.worker_id == ""

    def test_from_dict_rejects_invalid_types(self):
        with pytest.raises(ValueError):
            Message.from_dict({"type": "task", "payload": []})
        with pytest.raises(ValueError):
            Message.from_dict({"type": "task", "worker_id": 123})

    def test_from_json_roundtrip(self):
        msg  = make_message(MessageType.TASK, {"route": "add", "data": {}}, worker_id="w2")
        msg2 = Message.from_json(msg.to_json())
        assert msg2.id == msg.id
        assert msg2.type == msg.type

    @pytest.mark.parametrize("mt", list(MessageType))
    def test_all_message_types_serialize(self, mt):
        msg = make_message(mt, {})
        d   = msg.to_dict()
        assert d["type"] == mt.value


class TestFrame:
    def test_to_json_and_from_json(self):
        frame  = Frame(id="abc", type="task", enc="base64abc==", token="tok123")
        frame2 = Frame.from_json(frame.to_json())
        assert frame2.id    == "abc"
        assert frame2.type  == "task"
        assert frame2.enc   == "base64abc=="
        assert frame2.token == "tok123"

    def test_missing_token_defaults_to_empty(self):
        raw   = json.dumps({"id": "x", "type": "ping", "enc": "abc"})
        frame = Frame.from_json(raw)
        assert frame.token == ""

    def test_invalid_json_raises(self):
        with pytest.raises(Exception):
            Frame.from_json("{not valid json")

    def test_non_object_json_raises(self):
        with pytest.raises(ValueError):
            Frame.from_json("[]")

    def test_non_string_fields_raise(self):
        with pytest.raises(ValueError):
            Frame.from_json(json.dumps({"id": 1, "type": "ping", "enc": ""}))


class TestMakeMessage:
    def test_basic(self):
        msg = make_message(MessageType.AUTH, {"worker_id": "w1"}, worker_id="w1")
        assert msg.type == MessageType.AUTH
        assert msg.payload["worker_id"] == "w1"
        assert msg.worker_id == "w1"

    def test_default_payload_is_empty_dict(self):
        msg = make_message(MessageType.PING)
        assert msg.payload == {}

    def test_ids_are_unique(self):
        ids = {make_message(MessageType.PING).id for _ in range(100)}
        assert len(ids) == 100

