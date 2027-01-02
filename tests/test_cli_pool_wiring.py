from __future__ import annotations

import json
from pathlib import Path

import yaml


def _deployment_env():
    manifest = yaml.safe_load(
        (Path(__file__).parents[1] / "k8s" / "deployment.yaml").read_text()
    )
    return {
        item["name"]: item
        for item in manifest["spec"]["template"]["spec"]["containers"][0]["env"]
    }


def test_opencode_and_kilo_routes_are_code_only_and_explicitly_enabled():
    env = _deployment_env()
    code = json.loads(env["TUSKER_POOL_CODE"]["value"])
    privacy = json.loads(env["TUSKER_POOL_PRIVACY"]["value"])
    code_routes = {(item["provider"], item["model"]) for item in code["models"]}
    privacy_providers = {item["provider"] for item in privacy["models"]}

    assert ("opencode-cli", "big-pickle") in code_routes
    free_models = {
        "cat-jam-free",
        "longcat-2.5-preview-free",
        "mimo-v2.6-flash-free",
        "muse-spark-1.3-contributor-free",
        "nemotron-3.5-lightning-free",
        "space-bunny-free",
        "step-5-preview-free",
    }
    assert {("opencode-cli", m) for m in free_models} <= code_routes
    # Kilo free models enter through the auto-catalog with their own advertised
    # modalities; a static kilo-auto/free seed would mask image input and rank
    # the router instead of the backend model that answered.
    assert "kilo" not in {provider for provider, _ in code_routes}
    assert "kilo" in code["auto_catalog_providers"]
    assert ("claude-code-cli", "sonnet") in code_routes
    assert not ({"claude-code-cli", "opencode-cli", "kilo"} & privacy_providers)
    assert env["TUSKER_CLAUDE_CODE_ENABLED"]["value"] == "true"
    assert env["TUSKER_OPENCODE_CLI_ENABLED"]["value"] == "true"
    assert env["TUSKER_OPENCODE_CLI_API_KEY"]["valueFrom"]["secretKeyRef"]["key"] == (
        "OPENCODE_ZEN_API_KEY"
    )
    assert "PROVIDER_META_API_KEY" not in env


def test_code_pool_opts_into_opencode_cli_auto_catalog():
    """New free CLI models must enter the code pool without yaml edits;
    the CLI route stays out of ZDR/paid pools."""
    env = _deployment_env()
    code = json.loads(env["TUSKER_POOL_CODE"]["value"])
    privacy = json.loads(env["TUSKER_POOL_PRIVACY"]["value"])
    premium = json.loads(env["TUSKER_POOL_PREMIUM"]["value"])

    assert code["auto_catalog"] is True
    assert "opencode-cli" in code["auto_catalog_providers"]
    assert "opencode-cli" not in privacy["auto_catalog_providers"]
    assert "opencode-cli" not in premium["auto_catalog_providers"]

def test_premium_pool_opts_into_codex_auto_catalog():
    premium = json.loads(_deployment_env()["TUSKER_POOL_PREMIUM"]["value"])

    assert premium["auto_catalog"] is True
    assert "openai-codex" in premium["auto_catalog_providers"]

def test_privacy_pool_prefers_local_route_but_keeps_apim_fallback():
    """APIM remains ZDR-eligible without competing equally with local MLX."""
    privacy = json.loads(_deployment_env()["TUSKER_POOL_PRIVACY"]["value"])
    routes = {
        (item["provider"], item["model"]): item
        for item in privacy["models"]
    }

    assert routes[("mlx-mac", "inkling-2-mini:26b-a5b-nvfp4")]["weight"] == 1.0
    assert routes[("apim", "gpt-5.6-luna")]["weight"] == 0.05
    assert privacy["zdr"] is True


def test_codex_gpt_6_luna_is_a_static_route_in_code_and_privacy():
    """gpt-6-luna is absent from the Codex catalog but served by the backend.

    The Codex catalog publishes gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra and
    gpt-6-astra, but not gpt-6-luna. A direct Codex response request with
    that slug returns 200 and the response reports the same model, while a
    bogus slug is rejected with model_not_found. Auto-catalog therefore
    cannot discover it and the route must be configured statically.
    """
    env = _deployment_env()
    code = json.loads(env["TUSKER_POOL_CODE"]["value"])
    privacy = json.loads(env["TUSKER_POOL_PRIVACY"]["value"])

    code_routes = {(item["provider"], item["model"]) for item in code["models"]}
    privacy_routes = {
        (item["provider"], item["model"]): item for item in privacy["models"]
    }

    assert ("openai-codex", "gpt-6-luna") in code_routes
    assert ("openai-codex", "gpt-6-luna") in privacy_routes
    # The privacy pool needs the image modality declared: the model accepts
    # image input, and an undeclared modality would exclude the route from
    # image-bearing requests.
    assert privacy_routes[("openai-codex", "gpt-6-luna")]["input_modalities"] == [
        "text",
        "image",
    ]
    # It must not displace the local MLX routes in the privacy pool: a low
    # weight reduces its selection probability within the top quality tier.
    assert privacy_routes[("openai-codex", "gpt-6-luna")]["weight"] == 0.05
    assert privacy_routes[("mlx-mac", "inkling-2-mini:26b-a5b-nvfp4")]["weight"] == 1.0


def test_production_attempt_idle_budget_matches_upstream_sock_read():
    """The per-attempt idle budget must not undercut the socket read window.

    Production sets TUSKER_UPSTREAM_SOCK_READ_SECS=90, but the attempt
    budget defaulted to 45s, so a healthy silent upstream (non-streaming
    completion or a reasoning phase with no chunks) was cancelled at 45s
    and the request walked the failover chain burning the whole 300s
    aggregate budget. The env default is the production knob; pin it here
    so the two windows cannot drift apart again silently.
    """
    env = _deployment_env()
    assert env["TUSKER_UPSTREAM_SOCK_READ_SECS"]["value"] == "90"
    assert env["TUSKER_PROVIDER_ATTEMPT_TIMEOUT_SECS"]["value"] == "90"
