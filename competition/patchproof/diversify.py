"""Optional LLM-driven task diversification over OpenAI-compatible endpoints.

Diversification varies the *surface* of a deterministic template — the prose
description and, when ``rewrite_source`` is set, the service source's internal
identifier names, comments and harmless restructuring — while the hidden tests,
the reference fix and the exploit structure stay valid. The LLM must keep every
public function's name and signature, every secret/flag value and every
observable behavior identical, so the validator still sees the exploit succeed
on the vulnerable file and fail on the fix. Validation decides what is kept,
never the LLM, and every task records its generator models as ``<service>:
<model>`` for the manifest.

Keys are read from the gitignored ``.env`` beside the checkout, never embedded.
Diversification runs on the train split only; the sealed split stays template
only so a fresh-seed regeneration remains LLM-free and deterministic.
"""

import json
import random
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

_SERVICES = (
    ("openai", "OPENAI_API_KEY", "https://api.openai.com/v1/chat/completions"),
    ("openrouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions"),
    # Nebius Token Factory (the competition's Nebius endpoint), OpenAI-compatible.
    ("nebius", "NEBIUS_API_KEY", "https://api.tokenfactory.nebius.com/v1/chat/completions"),
)

DEFAULT_MODELS = {
    "openai": "gpt-5-mini",
    "openrouter": "openai/gpt-4.1-mini",
    "nebius": "zai-org/GLM-5.4",
}


def _load_dotenv() -> dict[str, str]:
    values: dict[str, str] = {}
    path = Path(__file__).resolve().parents[2] / ".env"
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return values


def available() -> list[tuple[str, str]]:
    """The ``(service, model)`` pairs that have a key in the checkout's .env."""
    keys = _load_dotenv()
    return [(service, DEFAULT_MODELS[service]) for service, variable, _ in _SERVICES if keys.get(variable)]


def _chat(service: str, api_key: str, base_url: str, model: str, prompt: str, temperature: float) -> str:
    request = urllib.request.Request(
        base_url,
        data=json.dumps(
            {
                "model": model,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def _pick_json(content: str) -> dict:
    """Extract the first balanced JSON object from a model reply that may carry prose."""
    open_at = content.find("{")
    if open_at == -1:
        raise ValueError("no JSON object in the model reply")
    depth = 0
    in_string = False
    escaped = False
    for index in range(open_at, len(content)):
        char = content[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                parsed = json.loads(content[open_at : index + 1])
                if isinstance(parsed, dict):
                    return parsed
                raise ValueError("the JSON value is not an object")
    raise ValueError("unterminated JSON object in the model reply")


class Diversifier:
    """Varies wording (and, with ``rewrite_source``, the service source) through one
    configured service; ``record`` names it for the manifest."""

    def __init__(
        self,
        service: str,
        model: str,
        temperature: float = 0.8,
        calls: int | None = None,
        rewrite_source: bool = False,
    ):
        keys = _load_dotenv()
        entry = next((item for item in _SERVICES if item[0] == service), None)
        if entry is None:
            raise ValueError(f"unknown service {service!r}; expected one of {[s for s, _, _ in _SERVICES]}")
        _, variable, base_url = entry
        api_key = keys.get(variable)
        if not api_key:
            raise RuntimeError(f"{variable} is not set in the checkout's .env")
        self.service = service
        self.model = model
        self.record = f"{service}: {model}"
        self.temperature = temperature
        self.rewrite_source = rewrite_source
        self.api_key = api_key
        self.base_url = base_url
        self.calls = calls
        self.used = 0

    def _vary(self, template, rng: random.Random) -> dict | None:
        if self.calls is not None and self.used >= self.calls:
            return None
        if self.rewrite_source:
            prompt = (
                "You are preparing a security-fix exercise. Rewrite the surface of this single-file Python "
                "service WITHOUT changing its behavior: change the description sentence, rename internal "
                "identifier names (variables, helper-name spellings), reword comments, and swap example "
                "domain strings, but keep EVERY public function name and its signature EXACTLY as given, "
                "keep every secret, token, flag and test value EXACTLY, and keep imports within the allowed "
                "list. Rewrite BOTH the vulnerable source and the reference fix the same way so they still "
                "differ only by the security fix. Answer with JSON only:\n"
                '{"description": "...", "vulnerable_source": "...", "reference_fix": "..."}\n\n'
                f"Allowed imports: {', '.join(template.allowed_imports)}\n"
                f"Interface spec: {json.dumps(template.interface_spec, sort_keys=True)}\n\n"
                f"Vulnerable source:\n{template.vulnerable_source}\n\nReference fix:\n{template.reference_fix}"
            )
        else:
            prompt = (
                "You are preparing a security-fix exercise. Rewrite only the surface wording of this "
                "Python service exercise: the description sentence, and the non-security comment text. "
                "Keep every function name, signature, secret value, test and behavior EXACTLY as given. "
                'Answer with JSON: {"description": "..."} only.\n\nDescription: ' + template.description
            )
        try:
            temperature = max(0.2, min(1.2, self.temperature + (rng.random() - 0.5) * 0.2))
            content = _chat(self.service, self.api_key, self.base_url, self.model, prompt, temperature)
            self.used += 1
            parsed = _pick_json(content)
        except (urllib.error.URLError, ValueError, KeyError, OSError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, dict):
            return None
        description = parsed.get("description")
        if not isinstance(description, str) or len(description) > 240:
            return None
        result = {"description": description.strip()}
        if self.rewrite_source:
            vulnerable = parsed.get("vulnerable_source")
            reference = parsed.get("reference_fix")
            if isinstance(vulnerable, str) and isinstance(reference, str):
                result["vulnerable_source"] = vulnerable
                result["reference_fix"] = reference
        return result

    def apply(self, templates, family: str):
        rng = random.Random(f"diversify:{self.service}:{family}")
        varied = []
        for template in templates:
            change = self._vary(template, rng)
            if change is not None:
                varied.append(
                    replace(
                        template,
                        description=change["description"],
                        vulnerable_source=change.get("vulnerable_source", template.vulnerable_source),
                        reference_fix=change.get("reference_fix", template.reference_fix),
                        generator_models=[self.record],
                    )
                )
            else:
                varied.append(template)
        return varied


def build_diversifiers(
    specs: list[tuple[str, str]], calls: int | None = None, rewrite_source: bool = False
) -> list[Diversifier]:
    """One :class:`Diversifier` per ``(service, model)`` spec with a key on disk."""
    return [Diversifier(service, model, calls=calls, rewrite_source=rewrite_source) for service, model in specs]


def apply_all(diversifiers: list[Diversifier], templates, family: str):
    for diversifier in diversifiers:
        templates = diversifier.apply(templates, family)
    return templates
