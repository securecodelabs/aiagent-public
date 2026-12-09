#!/usr/bin/env python3
"""Manage an authenticated, loopback-only development Qdrant container."""

import argparse
import json
import os
import subprocess
import sys

IMAGE = "qdrant/qdrant:v1.20.3@sha256:688a2aad51c5d5321b475f797ba54d706c712988b80a20d4a56bc70b321f3649"
NAME = "aiagent-qdrant"
VOLUME = "ragqdrant"
LABEL = "io.securecodelabs.aiagent.qdrant"
SERVER_KEY = "QDRANT__SERVICE__API_KEY"
PORTS = {"6333/tcp": "6333", "6334/tcp": "6334"}


def invoke(engine, args, env=None):
    # Never print engine output: inspect and failures can contain credentials.
    try:
        result = subprocess.run([engine, *args], env=env, capture_output=True,
                                text=True, check=False, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("container engine unavailable or timed out") from exc
    if result.returncode:
        raise RuntimeError("container command failed; check the engine and container state")
    return result.stdout


def inspect_existing(engine):
    listing = invoke(engine, ["container", "ls", "--all", "--format", "json"])
    names = [json.loads(line).get("Names", "") for line in listing.splitlines() if line.strip()]
    if NAME not in names:
        return None
    return json.loads(invoke(engine, ["inspect", "--type", "container", NAME]))[0]


def validate_existing(info, key):
    cfg = info.get("Config", {})
    # Docker reports bindings in HostConfig; WSL Containers exposes top-level Ports.
    bindings = info.get("HostConfig", {}).get("PortBindings")
    if bindings is None:
        bindings = info.get("Ports", {})
    expected = {p: [{"HostIp": "127.0.0.1", "HostPort": host}] for p, host in PORTS.items()}
    env = dict(item.split("=", 1) for item in cfg.get("Env", []) if "=" in item)
    if (cfg.get("Labels", {}).get(LABEL) != "1" or cfg.get("Image") != IMAGE
            or bindings != expected or env.get(SERVER_KEY) != key
            or env.get("QDRANT__SERVICE__READ_ONLY_API_KEY")
            or info.get("HostConfig", {}).get("NetworkMode") == "host"):
        raise RuntimeError("existing Qdrant is not managed with these security settings; "
                           "inspect and remove its container explicitly, preserving ragqdrant, then retry")


def start(engine):
    key = os.environ.get("QDRANT_API_KEY", "")
    if len(key) < 32 or not key.isascii() or any(ch.isspace() for ch in key):
        raise RuntimeError("set QDRANT_API_KEY to a random ASCII key of at least 32 characters without whitespace")
    existing = inspect_existing(engine)
    if existing is not None:
        validate_existing(existing, key)
        invoke(engine, ["start", NAME])
    else:
        env = os.environ.copy()
        env[SERVER_KEY] = key
        ports = [arg for port, host in PORTS.items()
                 for arg in ("--publish", "127.0.0.1:" + host + ":" + port.split("/")[0])]
        invoke(engine, ["run", "--detach", "--name", NAME,
                        "--label", LABEL + "=1",
                        *ports,
                        "--env", SERVER_KEY,
                        "--volume", VOLUME + ":/qdrant/storage", IMAGE], env=env)
    print("Qdrant started on loopback ports " + "/".join(PORTS.values()) + " with API-key authentication.")


def stop(engine):
    existing = inspect_existing(engine)
    if existing is None:
        print("Qdrant is already stopped.")
        return
    if existing.get("Config", {}).get("Labels", {}).get(LABEL) != "1":
        raise RuntimeError("refusing to remove an unmanaged container; inspect it explicitly first")
    invoke(engine, ["rm", "--force", NAME])
    print("Qdrant container removed; the ragqdrant data volume is preserved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop"])
    parser.add_argument("--engine", default="wslc.exe" if sys.platform == "win32" else "docker")
    args = parser.parse_args()
    try:
        (start if args.action == "start" else stop)(args.engine)
    except (RuntimeError, ValueError, KeyError) as exc:
        # Only our fixed RuntimeError messages are safe to display.
        print(str(exc) if isinstance(exc, RuntimeError) else "invalid container metadata", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
