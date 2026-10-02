"""Smoke-test configured Admin -> Python -> provider calls without exposing secrets."""
import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import get_settings
from app.services.ai_runtime_config_service import AiRuntimeConfigService


async def main() -> int:
    settings = get_settings()
    config = await AiRuntimeConfigService().get("vehicle_chatbot", use_cache=False)
    if not config:
        print("FAIL: No valid Admin vehicle_chatbot configuration, or runtime endpoint unavailable.")
        print("Open Admin > AI > Task configs and bind vehicle_chatbot to an enabled model and active API key.")
        return 1
    print(json.dumps({"provider": config.get("provider"), "model": config.get("model"),
                      "taskConfigId": config.get("taskConfigId"), "hasKey": bool(config.get("apiKey"))}))
    history = [{"role": "user", "content": "Xin chao, ban co the giup toi gi?"}]
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8001", timeout=40,
                                 headers={"X-API-Key": settings.internal_api_key}) as client:
        for path, body in [
            ("plan", {"taskCode": "vehicle_chatbot", "history": history}),
            ("retrieve", {"query": "xin chao", "limit": 6, "documents": []}),
            ("complete", {"taskCode": "vehicle_chatbot", "history": history, "sources": [], "toolResults": []}),
        ]:
            response = await client.post(f"/assistant/{path}", json=body)
            if response.status_code != 200:
                try:
                    code = response.json().get("detail")
                except (ValueError, AttributeError):
                    code = None
                safe_code = code if isinstance(code, str) and code.startswith("AI_") and len(code) < 40 else "unexpected response"
                print(f"FAIL: {path} HTTP {response.status_code} ({safe_code})")
                return 1
            result = response.json()
            if path == "complete":
                assert result["content"].strip() and result["sources"] == []
                assert isinstance(result["suggestHandoff"], bool)
                print("PASS: complete returned a real model answer with the expected contract.")
            elif path == "plan":
                assert result["query"].strip() and isinstance(result["tools"], list)
                print("PASS: plan returned a real model plan.")
            else:
                assert result == []
                print("PASS: retrieval returned no fabricated sources.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except httpx.HTTPError:
        print("FAIL: Cannot reach backend, Python, or provider. Check server logs.")
        raise SystemExit(1)
