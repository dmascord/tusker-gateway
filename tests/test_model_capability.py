"""Tests for persisted model capability evidence and input probes."""
from __future__ import annotations

import base64
import json
import struct
import time
import zlib
from typing import Any

import pytest

from tusker_gateway.model_capability import (
    MODEL_CAPABILITY_PROBE_VERSION,
    ModelCapabilityDB,
)
from tusker_gateway.modality_qualification import (
    _candidate_pairs,
    _classify_http_failure,
    _messages_for_modality,
    probe_input_model,
)
from tusker_gateway.endpoints import _record_media_capabilities


def test_modality_runner_probes_ollama_cloud_without_catalog_image_metadata():
    """Ollama UI capabilities are absent from its /v1/models response."""
    from types import SimpleNamespace

    manager = SimpleNamespace(
        models={
            "privacy": [
                SimpleNamespace(
                    provider="ollama-cloud",
                    model="glm-5.3-flash",
                    input_modalities=frozenset({"text"}),
                ),
                SimpleNamespace(
                    provider="synthetic",
                    model="text-only",
                    input_modalities=frozenset({"text"}),
                ),
            ]
        },
        _catalog_entry_for=lambda spec: None,
    )

    assert _candidate_pairs(
        manager,
        object(),
        ["privacy"],
        modality="image",
        include_unadvertised=False,
        providers=set(),
        model_pairs=set(),
    ) == [("ollama-cloud", "glm-5.3-flash")]


class _Response:
    def __init__(self, status: int, body: Any, headers: dict[str, str] | None = None):
        self.status = status
        self._body = body
        self.headers = headers or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def read(self) -> bytes:
        if isinstance(self._body, bytes):
            return self._body
        return json.dumps(self._body).encode()

    async def json(self) -> Any:
        return self._body


class _Session:
    def __init__(self, response: _Response):
        self.response = response
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def post(self, url: str, **kwargs: Any) -> _Response:
        self.calls.append((url, kwargs))
        return self.response


def test_model_capability_db_round_trip_and_catalog_does_not_downgrade_probe(tmp_path):
    db = ModelCapabilityDB(str(tmp_path / "model-capability.db"))

    passed = db.record(
        provider="OpenRouter",
        model="vision/model",
        capability="input-image",
        status="passed",
        source="modality_probe",
        http_status=200,
        latency_ms=42.5,
    )
    assert passed.provider == "openrouter"
    assert passed.capability == "input_image"
    assert passed.verified is True

    retained = db.record(
        provider="openrouter",
        model="vision/model",
        capability="input_image",
        status="advertised",
        source="catalog",
    )
    assert retained.status == "passed"
    assert db.get("openrouter", "vision/model", "input_image").status == "passed"

    summary = db.status()
    assert summary["total_records"] == 1
    assert summary["verified_models"] == 1
    assert summary["by_capability"]["input_image"]["passed"] == 1


def test_model_capability_db_persists_auth_failed_as_unavailable(tmp_path):
    db = ModelCapabilityDB(str(tmp_path / "model-capability.db"))
    record = db.record(
        provider="synthetic",
        model="auth-bad",
        capability="structured_output",
        status="auth_failed",
        source="structured_probe",
        http_status=401,
        failure_class="auth",
    )
    assert record.status == "unavailable"
    assert record.failure_class == "auth"
    assert record.transient is True


def test_model_capability_db_keeps_unsupported_as_authoritative(tmp_path):
    db = ModelCapabilityDB(str(tmp_path / "model-capability.db"))
    db.record(
        provider="groq",
        model="text-only",
        capability="input_image",
        status="unsupported",
        source="modality_probe",
        http_status=400,
        failure_class="modality_rejected",
    )
    db.record(
        provider="groq",
        model="text-only",
        capability="input_image",
        status="discovered",
        source="capability_registry",
    )
    record = db.get("groq", "text-only", "input_image")
    assert record is not None
    assert record.status == "unsupported"
    assert record.transient is False


@pytest.mark.asyncio
async def test_probe_input_model_records_only_safe_result_shape():
    session = _Session(_Response(200, {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
    }))

    result = await probe_input_model(
        session,
        base_url="http://gateway.test",
        api_key="gateway-key",
        provider="openrouter",
        model="vision/model",
        modality="image",
    )

    assert result["status"] == "passed"
    assert result["capability"] == "input_image"
    assert result["http_status"] == 200
    assert "body" not in result
    assert session.calls[0][0] == "http://gateway.test/v1/chat/completions"
    payload = session.calls[0][1]["json"]
    assert payload["model"] == "openrouter::vision/model"
    assert payload["messages"][0]["content"][1]["type"] == "image_url"


@pytest.mark.asyncio
async def test_probe_input_model_separates_unsupported_from_transient():
    unsupported = _Session(_Response(400, {"error": "image input not supported"}))
    result = await probe_input_model(
        unsupported,
        base_url="http://gateway.test",
        api_key="gateway-key",
        provider="groq",
        model="text-only",
        modality="image",
    )
    assert result["status"] == "unsupported"
    assert result["failure_class"] == "modality_rejected"

    assert _classify_http_failure(429, "global quota exceeded") == (
        "unavailable",
        "rate_limited",
    )
    assert _classify_http_failure(401, "unauthorized") == ("auth_failed", "auth")


def test_probe_payloads_cover_supported_input_shapes():
    assert _messages_for_modality("text")[0]["content"]
    assert _messages_for_modality("image")[0]["content"][1]["type"] == "image_url"
    assert _messages_for_modality("audio")[0]["content"][1]["type"] == "input_audio"
    assert _messages_for_modality("video")[0]["content"][1]["type"] == "video_url"
    assert MODEL_CAPABILITY_PROBE_VERSION == "model-capability-v2"

def test_known_capabilities_include_image_tools():
    from tusker_gateway.model_capability import KNOWN_CAPABILITIES

    assert "input_image_tools" in KNOWN_CAPABILITIES


def test_probe_image_data_url_is_a_decodable_png():
    """A truncated probe image makes strict decoders reject every image probe.

    Ollama's OpenAI shim returns 400 "Failed to load image or audio file" for
    a PNG whose IDAT chunk is cut short, which records a false capability
    negative for a vision-capable model. The probe's exact image is the one
    embedded in ``_messages_for_modality("image")``; this guards that
    artifact rather than the source string, so it catches any future
    regeneration that breaks it.
    """
    payload = _messages_for_modality("image")[0]["content"][1]["image_url"]["url"]
    prefix = "data:image/png;base64,"
    assert payload.startswith(prefix)
    raw = base64.b64decode(payload[len(prefix):], validate=True)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    offset = 8
    kinds: list[bytes] = []
    idat = b""
    while offset + 12 <= len(raw):
        (length,) = struct.unpack(">I", raw[offset : offset + 4])
        kind = raw[offset + 4 : offset + 8]
        body = raw[offset + 8 : offset + 8 + length]
        crc = raw[offset + 8 + length : offset + 12 + length]
        assert len(crc) == 4, f"{kind!r} chunk truncated"
        assert crc == struct.pack(
            ">I", zlib.crc32(kind + body) & 0xFFFFFFFF
        ), f"{kind!r} chunk CRC mismatch"
        kinds.append(kind)
        if kind == b"IDAT":
            idat += body
        offset += 12 + length

    assert offset == len(raw), "trailing bytes after declared chunks"
    assert kinds and kinds[0] == b"IHDR" and kinds[-1] == b"IEND"
    width, height, depth, color_type = struct.unpack(">IIBB", raw[16:26])
    assert (width, height, depth, color_type) == (128, 128, 8, 2)
    assert len(zlib.decompress(idat)) == height * (1 + width * 3)


def test_probe_image_middle_stripe_matches_composite_probe_answer():
    """The image+tools probe asks for a colour the fixture must actually show.

    The composite probe requires the model to report the colour of the
    image's *middle stripe* and only accepts ``IMAGE_PROBE_COLOR``. The
    fixture used to be a 2x2 quadrant grid with no stripe at all, so a
    vision-capable model could only pass by guessing; an honest model
    answered "this image has no middle stripe — any value I supplied would
    be invented rather than observed" and was recorded ``unsupported``
    (ollama-cloud/deepseek-v4.1-flash:1017, 2026-11-24). This guards the
    fixture the probe actually sends.
    """
    from tusker_gateway.tool_qualification import IMAGE_PROBE_COLOR

    payload = _messages_for_modality("image")[0]["content"][1]["image_url"]["url"]
    prefix = "data:image/png;base64,"
    raw = base64.b64decode(payload[len(prefix):], validate=True)

    offset = 8
    idat = b""
    while offset + 12 <= len(raw):
        (length,) = struct.unpack(">I", raw[offset : offset + 4])
        kind = raw[offset + 4 : offset + 8]
        if kind == b"IDAT":
            idat += raw[offset + 8 : offset + 8 + length]
        offset += 12 + length
    width, height = struct.unpack(">II", raw[16:24])
    filtered = zlib.decompress(idat)
    stride = 1 + width * 3
    # Every row of the fixture uses filter type 0 (None), so the scanline
    # bytes are literal RGB triples.
    row_filters = {filtered[y * stride] for y in range(height)}
    assert row_filters == {0}, "fixture must use unfiltered rows"

    def pixel(x: int, y: int) -> tuple[int, int, int]:
        start = y * stride + 1 + x * 3
        return tuple(filtered[start : start + 3])

    named = {"red": (220, 30, 30), "green": (30, 180, 70), "blue": (30, 120, 220)}
    assert IMAGE_PROBE_COLOR in named
    # The middle row is the stripe the probe names, so it must be the
    # accepted colour; the rows above and below must differ from it so a
    # model cannot pass by reporting one colour for the whole image.
    assert pixel(width // 2, height // 2) == named[IMAGE_PROBE_COLOR]
    assert pixel(width // 2, 0) != named[IMAGE_PROBE_COLOR]
    assert pixel(width // 2, height - 1) != named[IMAGE_PROBE_COLOR]


def test_successful_media_capability_records_are_provider_model_scoped(tmp_path):
    db = ModelCapabilityDB(str(tmp_path / "model-capability.db"))

    class Request:
        app = {"model_capabilities": db}

    _record_media_capabilities(
        Request(),
        provider="openrouter",
        model="openrouter::google/gemini-image",
        capabilities=("output_image", "image_generations"),
        started=time.monotonic(),
    )

    assert db.get("openrouter", "google/gemini-image", "output_image").status == "passed"
    assert db.get("openrouter", "google/gemini-image", "image_generations").status == "passed"
