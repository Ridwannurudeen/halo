#!/usr/bin/env bash
# Checks how the eval's serving helpers see OpenRouter: health URL, health check and model listing (no key sent).
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
"${PYTHON:-python}" - <<'PY'
from competition.patchproof import serving
url = "https://openrouter.ai/api/v1"
print("health url", serving.health_url_for(url))
try:
    print("healthy?", serving._healthy(serving.health_url_for(url)))
except Exception as e:
    print("health error", type(e).__name__, e)
try:
    models = serving.listed_models(url, timeout=15)
    print("listed", len(models), "openai/gpt-oss-20b" in models)
except Exception as e:
    print("models error", type(e).__name__, e)
PY
