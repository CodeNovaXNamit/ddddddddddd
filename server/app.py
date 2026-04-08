# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
FastAPI application for the Smart Traffic Env Environment.

This module creates an HTTP server that exposes the SmartTrafficEnvironment
over HTTP and WebSocket endpoints, compatible with EnvClient.

Endpoints:
    - POST /reset: Reset the environment
    - POST /step: Execute an action
    - GET /state: Get current environment state
    - GET /schema: Get action/observation schemas
    - WS /ws: WebSocket endpoint for persistent sessions

Usage:
    # Development (with auto-reload):
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

    # Production:
    uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 4

    # Or run directly:
    python -m server.app
"""

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from ..models import SmartTrafficAction, SmartTrafficObservation
    from .smart_traffic_env_environment import SmartTrafficEnvironment
except ModuleNotFoundError:
    from models import SmartTrafficAction, SmartTrafficObservation
    from server.smart_traffic_env_environment import SmartTrafficEnvironment


# Create the app with web interface and README integration
app = create_app(
    SmartTrafficEnvironment,
    SmartTrafficAction,
    SmartTrafficObservation,
    env_name="smart_traffic_env",
    max_concurrent_envs=1,  # increase this number to allow more concurrent WebSocket sessions
)


def main() -> None:
    """
    Entry point for direct execution via uv run or python -m.

    This function enables running the server without Docker:
        uv run --project . server
        uv run --project . server --port 8001
        python -m smart_traffic_env.server.app

    For production deployments, consider using uvicorn directly with
    multiple workers:
        uvicorn smart_traffic_env.server.app:app --workers 4
    """
    import os
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
