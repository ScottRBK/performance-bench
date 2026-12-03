"""Tests for prompt token calibration across server capabilities."""

from __future__ import annotations

from performance_bench.client import BenchmarkClient
from performance_bench.config import BenchmarkConfig, EndpointMode, WorkloadType
from performance_bench.tokenizer import TokenCalibrator
from tests.mock_server import MockOpenAIServer


async def test_calibrator_uses_v1_tokenize_and_omits_url_in_dict(
    mock_server: MockOpenAIServer,
) -> None:
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model")
    async with BenchmarkClient(cfg) as client:
        calibrator = TokenCalibrator(
            client,
            "test-model",
            EndpointMode.CHAT,
            chat_template_kwargs={"enable_thinking": True},
        )
        cal = await calibrator.calibrate(WorkloadType.PROSE)
        assert cal.method == "tokenize_endpoint"
        assert cal.tokens_per_block > 50
        assert "tokenize_url" not in cal.to_dict()

        _, est = await calibrator.resolve_block_count(
            workload=WorkloadType.PROSE,
            target_tokens=5000,
            cache_mode="cold",
        )
        assert abs(est - 5000) / 5000 < 0.03

        tok_reqs = [r for r in mock_server.state.requests if r["path"] == "/v1/tokenize"]
        assert tok_reqs
        assert tok_reqs[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": True}


async def test_calibrator_supports_vllm_root_chat_tokenize(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.expose_v1_tokenize = False
    mock_server.state.expose_root_chat_tokenize = True
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model")
    async with BenchmarkClient(cfg) as client:
        calibrator = TokenCalibrator(client, "test-model", EndpointMode.CHAT)
        cal = await calibrator.calibrate(WorkloadType.CODE)
        assert cal.method == "tokenize_endpoint"
        assert cal.tokenize_style == "openai_chat"
        assert cal.tokenize_url == f"{mock_server.root_url}/tokenize"


async def test_calibrator_falls_back_to_root_llamacpp_tokenize(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.expose_v1_tokenize = False
    mock_server.state.expose_root_tokenize = True
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model")
    async with BenchmarkClient(cfg) as client:
        calibrator = TokenCalibrator(client, "test-model", EndpointMode.CHAT)
        cal = await calibrator.calibrate(WorkloadType.CODE)
        assert cal.method == "tokenize_endpoint"
        assert cal.tokenize_style == "llamacpp"


async def test_calibrator_falls_back_to_usage_probe_when_no_tokenize(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.expose_v1_tokenize = False
    mock_server.state.expose_root_tokenize = False
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model")
    async with BenchmarkClient(cfg) as client:
        calibrator = TokenCalibrator(client, "test-model", EndpointMode.CHAT)
        cal = await calibrator.calibrate(WorkloadType.STRUCTURED)
        assert cal.method == "usage_probe"
        assert cal.tokens_per_block > 50


async def test_calibrator_falls_back_to_heuristic_when_no_usage(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.expose_v1_tokenize = False
    mock_server.state.expose_root_tokenize = False
    mock_server.state.emit_usage = False
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model")
    async with BenchmarkClient(cfg) as client:
        calibrator = TokenCalibrator(client, "test-model", EndpointMode.CHAT)
        cal = await calibrator.calibrate(WorkloadType.PROSE)
        assert cal.method == "heuristic"
        assert cal.tokens_per_block > 50
