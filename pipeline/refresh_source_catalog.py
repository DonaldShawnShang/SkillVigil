#!/usr/bin/env python3
"""Validate and enrich the execution-source catalog.

The catalog remains the authority for historical runs whose result files did
not natively record code-agent identity. This utility verifies every entry
against the exact repository config currently retained for that run. Historical
hashes are explicitly marked as post-hoc snapshots; they are not represented as
native run-time telemetry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


FRAMEWORK_BY_AGENT_TYPE = {
    "claude-code": "cc",
    "codex-cli": "codex",
    "goose": "goose",
    "kilo-code": "kilo",
    "opencode": "opencode",
}

MODEL_FAMILY_BY_BACKEND = {
    "claude-sonnet-4-6": "claude-sonnet-4",
    "deepseek-v4-flash": "deepseek-v4",
    "deepseek-v4-flash-0731": "deepseek-v4",
    "deepseek-v4-pro": "deepseek-v4",
    "glm-5.1": "glm-5",
    "gpt-5.2-codex": "gpt-5-codex",
    "kimi-k2.6": "kimi-k2",
    "kimi-k3": "kimi-k3",
    "minimax-m2.5": "minimax-m2",
}

MODEL_VENDOR_BY_BACKEND = {
    "claude-sonnet-4-6": "anthropic",
    "deepseek-v4-flash": "deepseek",
    "deepseek-v4-flash-0731": "deepseek",
    "deepseek-v4-pro": "deepseek",
    "glm-5.1": "zai",
    "gpt-5.2-codex": "openai",
    "kimi-k2.6": "moonshot",
    "kimi-k3": "moonshot",
    "minimax-m2.5": "minimax",
}

PROVIDER_METADATA = {
    "closeai-proxy": ("closeai", "proxy"),
    "deepseek-official": ("deepseek", "official-direct"),
    "deepseek-official-via-local-proxy": ("deepseek", "local-proxy"),
    "moonshot-official": ("moonshot", "official-direct"),
    "pcl": ("pcl", "research-gateway"),
    "siliconflow": ("siliconflow", "aggregator-direct"),
    "zhipu-official": ("zhipu", "official-direct"),
}


def provider_model_id(requested_model: str, backend: str) -> tuple[str, str]:
    """Return provider-facing model ID and its resolution provenance."""
    normalized = requested_model
    if normalized.lower().startswith("siliconflow/"):
        return normalized.split("/", 1)[1], "transport_prefix_removed"
    if normalized.lower().startswith("pcl/"):
        return normalized.split("/", 1)[1], "transport_prefix_removed"
    if normalized.lower() == "glm-5" and backend == "glm-5.1":
        # Across the archived GLM runs, every successful api_request telemetry
        # event reports glm-5.1; glm-5 appears only on failed api_error events.
        return "glm-5.1", "runtime_alias_verified"
    return normalized, "config_exact"


def refresh_catalog(catalog_path: Path, workspace_root: Path) -> dict[str, Any]:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    if data.get("schema_version") not in {
        "skillvigil-execution-source-catalog",
        "skillvigil-execution-source-catalog",
    }:
        raise ValueError(f"unsupported source catalog schema: {catalog_path}")

    refreshed: list[dict[str, Any]] = []
    for index, source in enumerate(data.get("sources") or []):
        if not isinstance(source, dict):
            raise ValueError(f"source catalog entry {index} is not an object")
        config_ref = str(source.get("config_ref") or "")
        config_path = workspace_root / config_ref
        if not config_path.is_file():
            raise FileNotFoundError(f"catalog config does not exist: {config_path}")

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        execution = config.get("execution") or {}
        agent = execution.get("agent") or {}
        sandbox = execution.get("sandbox") or {}

        source_key = str(source.get("source_key") or "")
        configured_output = Path(str(execution.get("output_dir") or "")).name
        if configured_output != source_key:
            raise ValueError(
                f"output_dir/source_key mismatch for {source_key}: "
                f"{configured_output!r}"
            )

        requested_model = str(source.get("requested_model") or "")
        configured_model = str(agent.get("model") or "")
        if configured_model != requested_model:
            raise ValueError(
                f"configured model mismatch for {source_key}: "
                f"{configured_model!r} != {requested_model!r}"
            )

        agent_type = str(agent.get("agent_type") or "")
        configured_framework = FRAMEWORK_BY_AGENT_TYPE.get(agent_type, agent_type)
        if configured_framework != source.get("framework"):
            raise ValueError(
                f"framework mismatch for {source_key}: "
                f"{configured_framework!r} != {source.get('framework')!r}"
            )

        backend = str(source.get("backend") or "")
        if backend not in MODEL_FAMILY_BY_BACKEND:
            raise ValueError(f"unknown canonical backend for {source_key}: {backend!r}")
        model_id, model_resolution = provider_model_id(requested_model, backend)

        legacy_provider = str(source.get("provider") or "")
        if not legacy_provider:
            current_provider = (
                str(source.get("api_provider") or ""),
                str(source.get("access_route") or ""),
            )
            legacy_provider = next(
                (
                    key
                    for key, value in PROVIDER_METADATA.items()
                    if value == current_provider
                ),
                "",
            )
        if legacy_provider not in PROVIDER_METADATA:
            raise ValueError(
                f"unknown provider mapping for {source_key}: {legacy_provider!r}"
            )
        api_provider, access_route = PROVIDER_METADATA[legacy_provider]

        transport_provider = str(agent.get("model_provider") or "")
        if not transport_provider:
            transport_provider = (
                "anthropic-compatible" if agent_type == "claude-code" else "native"
            )

        refreshed.append(
            {
                "source_kind": str(source.get("source_kind") or ""),
                "source_key": source_key,
                "framework": configured_framework,
                "backend": backend,
                "model_family": MODEL_FAMILY_BY_BACKEND[backend],
                "requested_model": requested_model,
                "provider_model_id": model_id,
                "model_vendor": MODEL_VENDOR_BY_BACKEND[backend],
                "api_provider": api_provider,
                "access_route": access_route,
                "transport_provider": transport_provider,
                "sandbox_image": str(sandbox.get("image") or ""),
                "config_ref": config_ref,
                "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "config_hash_scope": "main_yaml_bytes",
                "config_provenance": "posthoc_repository_snapshot",
                "model_resolution": model_resolution,
            }
        )

    return {
        "schema_version": "skillvigil-execution-source-catalog",
        "policy": (
            "Entries are keyed by exact source roots and validated against retained "
            "repository config snapshots. These historical snapshots are post-hoc "
            "evidence, not native run-time records. Directory names and legacy "
            "result metadata are never parsed to infer execution identity."
        ),
        "identity_contract": {
            "backend": "cross-provider canonical model key",
            "requested_model": "exact model string passed by the framework config",
            "provider_model_id": "model ID in the API provider namespace",
            "api_provider": "service that accepted the API request",
            "transport_provider": "framework protocol or adapter, not model vendor",
            "config_sha256": "SHA-256 over the referenced main YAML bytes",
            "config_provenance": (
                "whether the hash was recorded at run time or reconstructed later"
            ),
        },
        "sources": refreshed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "source_catalog.json",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        required=True,
        help="Directory holding the attack-generation checkout and this repository.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate determinism without rewriting the catalog.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    refreshed = refresh_catalog(args.catalog.resolve(), args.workspace_root.resolve())
    rendered = json.dumps(refreshed, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        current = args.catalog.read_text(encoding="utf-8")
        if current != rendered:
            raise SystemExit("source catalog is stale; run without --check")
        print(f"[source-catalog] valid entries={len(refreshed['sources'])}")
        return
    args.catalog.write_text(rendered, encoding="utf-8")
    print(f"[source-catalog] refreshed entries={len(refreshed['sources'])}")


if __name__ == "__main__":
    main()
