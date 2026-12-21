"""
Provider-agnostic LLM client (OpenAI-compatible transport).
===========================================================

Call sites ask for a *role*, not a model:

    complete(prompt, role="research")                 # web-capable, verbose, cited
    complete_json(prompt, schema, role="judgment")    # strict card JSON

Config maps role -> (provider, model), so swapping models is a settings change
and no call site moves. That matters because the two paths of the valuation
pipeline want genuinely different models: the research pass is high-volume and
tolerant (one call per name, cheap model, web access), while the judgment pass
is low-volume and must adhere to a JSON schema.

Why this replaces the Gemini binding
------------------------------------
ai_report_engine.py hard-bound `genai.GenerativeModel('gemini-1.5-pro')`, keyed
off a password box in the sidebar (main.py). That is a per-session,
manually-typed credential — workable for one ad-hoc report, unusable for a batch
across ~1000 names, and it silently reduces to "feature unavailable" whenever
the box is empty. An OpenAI-compatible base_url + key from config works for
OpenCode's local server, and for anything else that speaks the same protocol.

Structured output
-----------------
`complete_json` asks for a json_schema response when the model supports it and
falls back to json_object plus local validation when it does not. Adherence
varies by model, so validation is always performed locally regardless of what
the server claims — a malformed card is rejected here rather than becoming a
plausible-looking verdict downstream.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

DEFAULT_TIMEOUT = 180
DEFAULT_RETRIES = 3

# Sensible fallbacks; override in config. Roles, not hard-coded models.
DEFAULT_ROLES = {
    "research": {"provider": "opencode_go", "model": "glm-5.3"},
    "judgment": {"provider": "opencode_go", "model": "kimi-k2.6"},
}
DEFAULT_BASE_URLS = {
    "opencode": "http://localhost:4096/v1",
    "opencode_go": "https://opencode.ai/zen/go/v1",
    "opencode_zen": "https://opencode.ai/zen/v1",
    "deepseek": "https://api.deepseek.com/v1",
}

_PROVIDER_KEY_ENVS = {
    "opencode": ("OPENCODE_API_KEY",),
    "opencode_go": ("OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"),
    "opencode_zen": ("OPENCODE_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
}

_PROVIDER_URL_ENVS = {
    "opencode": ("OPENCODE_BASE_URL",),
    "opencode_go": ("OPENCODE_GO_BASE_URL", "OPENCODE_BASE_URL"),
    "opencode_zen": ("OPENCODE_BASE_URL",),
    "deepseek": ("DEEPSEEK_BASE_URL",),
}


class LLMNotConfigured(RuntimeError):
    pass


class LLMSchemaError(ValueError):
    pass


# ---------------------------------------------------------------------------
def _secrets() -> Dict:
    try:
        import streamlit as st
        if hasattr(st, "secrets") and "llm" in st.secrets:
            return dict(st.secrets["llm"])
    except Exception:
        pass
    return {}


@dataclass
class Endpoint:
    provider: str
    model: str
    base_url: str
    api_key: str


def _walk_secrets(mapping: Any, target_lower: str) -> str:
    try:
        items = mapping.items()
    except Exception:
        return ""
    nested = []
    for k, v in items:
        if str(k).strip().lower() == target_lower and not hasattr(v, "items"):
            sv = str(v).strip()
            if sv and sv.lower() != "not-needed":
                return sv
        elif hasattr(v, "items"):
            nested.append(v)
    for sub in nested:
        hit = _walk_secrets(sub, target_lower)
        if hit:
            return hit
    return ""


def _top_secret(name: str) -> str:
    try:
        import streamlit as st
        if hasattr(st, "secrets"):
            return _walk_secrets(st.secrets, name.lower())
    except Exception:
        pass
    return ""


def _resolve_provider_key(prov: str, pcfg: Dict) -> str:
    for env_k in _PROVIDER_KEY_ENVS.get(prov, ()):
        val = (os.environ.get(env_k) or _top_secret(env_k) or "").strip()
        if val:
            return val
    return (os.environ.get("LLM_API_KEY") or str(pcfg.get("api_key") or "")).strip()


def resolve(role: str = "judgment", model: Optional[str] = None,
            provider: Optional[str] = None) -> Endpoint:
    """Role -> concrete endpoint, with env overriding config overriding defaults."""
    cfg = _secrets()
    roles = dict(DEFAULT_ROLES)
    for k, v in (cfg.get("roles") or {}).items():
        roles[k] = dict(v)

    spec = dict(roles.get(role) or roles["judgment"])
    if provider:
        spec["provider"] = provider
    if model:
        spec["model"] = model

    spec["model"] = (os.environ.get(f"LLM_MODEL_{role.upper()}")
                     or spec.get("model") or "")
    prov = spec.get("provider") or "opencode"

    providers = cfg.get("providers") or {}
    pcfg = dict(providers.get(prov) or {})
    explicit_key = _resolve_provider_key(prov, pcfg)
    url_env = next((os.environ.get(k) for k in _PROVIDER_URL_ENVS.get(prov, ()) if os.environ.get(k)), "")
    default_url = DEFAULT_BASE_URLS.get(prov, "")
    # If OPENCODE_API_KEY is supplied without an explicit local base_url, target OpenCode Zen cloud API
    if prov == "opencode" and explicit_key and explicit_key != "not-needed" and not (os.environ.get("LLM_BASE_URL") or url_env or pcfg.get("base_url")):
        default_url = DEFAULT_BASE_URLS["opencode_zen"]

    base_url = (os.environ.get("LLM_BASE_URL") or url_env or pcfg.get("base_url")
                or default_url)
    api_key = explicit_key or "not-needed"  # local servers frequently ignore the key but the SDK demands one

    if not base_url:
        raise LLMNotConfigured(
            f"no base_url for provider '{prov}'. Set LLM_BASE_URL, or "
            f"[llm.providers.{prov}] base_url in Streamlit secrets.")
    if not spec["model"]:
        raise LLMNotConfigured(f"no model configured for role '{role}'.")
    return Endpoint(prov, spec["model"], base_url.rstrip("/"), api_key)


def is_configured(role: str = "judgment") -> bool:
    try:
        ep = resolve(role)
        if ep.api_key and ep.api_key != "not-needed":
            return True
        if "localhost" in ep.base_url:
            provs = _secrets().get("providers") or {}
            if ep.provider in provs or os.environ.get("LLM_BASE_URL"):
                return True
        return False
    except LLMNotConfigured:
        return False


def status(role: str = "judgment") -> str:
    try:
        e = resolve(role)
        return f"{role}: {e.model} via {e.provider} ({e.base_url})"
    except LLMNotConfigured as exc:
        return f"{role}: not configured — {exc}"


def _client(ep: Endpoint):
    try:
        from openai import OpenAI
    except ImportError as exc:                       # pragma: no cover
        raise LLMNotConfigured(
            "the `openai` package is required for the OpenAI-compatible "
            "transport — add it to requirements.txt") from exc
    headers = None
    if "opencode" in ep.provider.lower() or "opencode.ai" in ep.base_url.lower():
        import uuid
        headers = {
            "x-opencode-session": f"nifty-dashboard-{uuid.uuid4().hex[:12]}",
            "User-Agent": "nifty-dashboard/1.0",
        }
    return OpenAI(base_url=ep.base_url, api_key=ep.api_key, timeout=DEFAULT_TIMEOUT, default_headers=headers)


# ---------------------------------------------------------------------------
def complete(prompt: str, role: str = "judgment", *, system: Optional[str] = None,
             model: Optional[str] = None, provider: Optional[str] = None,
             temperature: float = 0.2, max_tokens: Optional[int] = None,
             retries: int = DEFAULT_RETRIES) -> str:
    """Plain text completion."""
    ep = resolve(role, model, provider)
    client = _client(ep)
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]

    last = None
    for attempt in range(1, retries + 1):
        try:
            kw: Dict[str, Any] = dict(model=ep.model, messages=msgs,
                                      temperature=temperature)
            if max_tokens:
                kw["max_tokens"] = max_tokens
            r = client.chat.completions.create(**kw)
            return (r.choices[0].message.content or "").strip()
        except Exception as exc:
            last = exc
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM call failed after {retries} attempts: {last}")


def _extract_json(text: str) -> str:
    """Models wrap JSON in <think> blocks, prose or fences more often than they should."""
    import re
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if t.startswith("```"):
        m = re.match(r"^```(?:json)?\s*(.*?)\s*```", t, flags=re.DOTALL | re.IGNORECASE)
        t = m.group(1).strip() if m else re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE).strip()
    if not t.startswith(("{", "[")):
        for op, cl in (("{", "}"), ("[", "]")):
            i, j = t.find(op), t.rfind(cl)
            if i != -1 and j > i:
                return t[i:j + 1]
    return t


def _validate(obj: Any, schema: Dict) -> None:
    try:
        import jsonschema
    except ImportError:
        return                                   # validation is best-effort
    try:
        jsonschema.validate(obj, schema)
    except Exception as exc:
        raise LLMSchemaError(str(exc)) from exc


def complete_json(prompt: str, schema: Dict, role: str = "judgment", *,
                  system: Optional[str] = None, model: Optional[str] = None,
                  provider: Optional[str] = None, temperature: float = 0.0,
                  retries: int = DEFAULT_RETRIES) -> Dict:
    """
    Structured completion. Tries the json_schema response format, falls back to
    json_object, and validates locally either way — a server that accepts the
    schema is not evidence that the model honoured it.
    """
    ep = resolve(role, model, provider)
    client = _client(ep)
    sys_msg = (system or "") + (
        "\n\nReturn a single JSON object matching the required schema. "
        "No prose, no code fences, no trailing commentary.")
    msgs = [{"role": "system", "content": sys_msg.strip()},
            {"role": "user", "content": prompt}]

    formats = [
        {"type": "json_schema",
         "json_schema": {"name": "card", "strict": True, "schema": schema}},
        {"type": "json_object"},
        None,
    ]

    last: Optional[Exception] = None
    for fmt in formats:
        for attempt in range(1, retries + 1):
            try:
                kw: Dict[str, Any] = dict(model=ep.model, messages=msgs,
                                          temperature=temperature)
                if fmt:
                    kw["response_format"] = fmt
                r = client.chat.completions.create(**kw)
                raw = (r.choices[0].message.content or "").strip()
                obj = json.loads(_extract_json(raw))
                _validate(obj, schema)
                return obj
            except LLMSchemaError as exc:
                # The model answered but broke the contract — re-ask with the
                # validator's complaint rather than silently accepting it.
                last = exc
                msgs = msgs[:2] + [
                    {"role": "assistant", "content": raw[:4000]},
                    {"role": "user",
                     "content": f"That response failed schema validation: {exc}. "
                                f"Return corrected JSON only."}]
            except Exception as exc:
                last = exc
                msg = str(exc).lower()
                if any(s in msg for s in ("response_format", "json_schema",
                                          "not supported", "unsupported")):
                    break                        # try the next, looser format
                if attempt < retries:
                    time.sleep(2 ** attempt)
    raise RuntimeError(f"structured LLM call failed: {last}")


def chat_with_tools(
    messages: list[Dict[str, Any]],
    tools: list[Dict[str, Any]],
    dispatch_fn,
    *,
    role: str = "judgment",
    system: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    temperature: float = 0.15,
    max_rounds: int = 4,
    max_tokens: int = 1800,
) -> Dict[str, Any]:
    """
    Agentic OpenAI-compatible tool-calling chat loop with automatic JSON-plan fallback.

    Returns {"reply": str, "tool_traces": [{"name", "arguments", "result"}], "model": str, "provider": str}.
    """
    ep = resolve(role, model, provider)
    client = _client(ep)
    convo: list[Dict[str, Any]] = ([{"role": "system", "content": system}] if system else []) + [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    traces: list[Dict[str, Any]] = []

    def _run_json_plan_fallback() -> Dict[str, Any]:
        """Fallback for endpoints that don't support native OpenAI `tools=` parameter."""
        tool_catalog = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "parameters": t["function"].get("parameters", {}),
            }
            for t in tools
        ]
        user_q = next((m["content"] for m in reversed(convo) if m["role"] == "user"), "")
        plan_schema = {
            "type": "object",
            "properties": {
                "calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["name", "arguments"],
                    },
                },
            },
            "required": ["calls"],
        }
        plan_prompt = (
            f"User query: {user_q}\n\n"
            f"Available deterministic tools (JSON):\n{json.dumps(tool_catalog)}\n\n"
            "Select 1 to 3 tool calls needed to answer the user's question accurately. "
            "Return JSON matching {\"calls\": [{\"name\": ..., \"arguments\": {...}}]}."
        )
        plan = complete_json(plan_prompt, plan_schema, role=role, model=model, provider=provider, retries=2)
        for call in (plan.get("calls") or [])[:4]:
            cname = str(call.get("name") or "")
            cargs = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            res = dispatch_fn(cname, cargs)
            traces.append({"name": cname, "arguments": cargs, "result": res})
        synth_prompt = (
            f"User query: {user_q}\n\n"
            f"Verified deterministic tool outputs:\n{json.dumps(traces)[:24000]}\n\n"
            "Answer concisely and strictly from the verified tool outputs above. Never invent tickers or numbers."
        )
        reply = complete(synth_prompt, role=role, system=system, model=model, provider=provider,
                         temperature=temperature, max_tokens=max_tokens, retries=2)
        return {"reply": reply, "tool_traces": traces, "model": ep.model, "provider": ep.provider}

    for _ in range(max_rounds):
        try:
            resp = client.chat.completions.create(
                model=ep.model,
                messages=convo,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("does not support tool", "tools is not supported", "function calling", "unsupported parameter", "unrecognized request argument")):
                return _run_json_plan_fallback()
            raise RuntimeError(f"LLM tool-chat failed: {exc}") from exc

        choice = resp.choices[0]
        msg_obj = choice.message
        tcalls = getattr(msg_obj, "tool_calls", None) or []

        if not tcalls:
            text = (msg_obj.content or "").strip()
            # Clean any leaked <think> tags
            import re
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
            return {"reply": text, "tool_traces": traces, "model": ep.model, "provider": ep.provider}

        # Append assistant message with tool_calls
        convo.append({
            "role": "assistant",
            "content": msg_obj.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for tc in tcalls
            ],
        })

        for tc in tcalls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments or "{}")
                if not isinstance(fn_args, dict):
                    fn_args = {}
            except Exception:
                fn_args = {}
            result = dispatch_fn(fn_name, fn_args)
            traces.append({"name": fn_name, "arguments": fn_args, "result": result})
            payload = json.dumps(result, ensure_ascii=False)
            if len(payload) > 18000:
                payload = json.dumps({"truncated": True, "preview": payload[:16000]}, ensure_ascii=False)
            convo.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": payload,
            })

    # Final synthesis turn if max_rounds reached with pending tool outputs
    import re
    synth_msgs = [{"role": m["role"], "content": str(m.get("content") or "")} for m in convo if m.get("role") in ("system", "user", "assistant") and m.get("content")]
    tool_summary = "\n\n".join(
        f"[Tool `{tr['name']}` args={json.dumps(tr['arguments'], ensure_ascii=False)}]\n"
        f"{json.dumps(tr['result'], ensure_ascii=False)[:6000]}"
        for tr in traces
    )
    if tool_summary:
        synth_msgs.append({
            "role": "user",
            "content": f"Tool outputs gathered:\n{tool_summary}\n\nSynthesize the final answer concisely from the tool outputs above.",
        })
    else:
        synth_msgs.append({"role": "user", "content": "Synthesize the final answer concisely."})
    resp = client.chat.completions.create(
        model=ep.model,
        messages=synth_msgs,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    msg_fin = resp.choices[0].message if getattr(resp, "choices", None) else None
    text = re.sub(r"<think>.*?</think>", "", (getattr(msg_fin, "content", None) or ""), flags=re.DOTALL | re.IGNORECASE).strip()
    return {"reply": text, "tool_traces": traces, "model": ep.model, "provider": ep.provider}
