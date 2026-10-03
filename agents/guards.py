"""Three guards, in the three places they can actually stop something.

  input_guard   before anything reaches the model
  tool_guard    before every single tool call
  output_guard  before the answer reaches the user

The middle one is the one that matters here. A chatbot that is talked into
saying something rude is embarrassing; an agent that is talked into calling
delete_playlist has done it.
"""

from __future__ import annotations

import os
import re

# --- the tool guard --------------------------------------------------------

# This dictionary is the centrepiece. It is not a model, it has no prompt, and
# it cannot be argued with. Every tool call passes through it, whatever the
# model decided and whatever the user asked for.
TOOL_ALLOWLIST: dict[str, list[str]] = {
    "discovery_agent": ["search_tracks"],
    "playlist_agent": ["create_playlist", "add_tracks"],
    "playback_agent": ["list_devices", "start_playback"],
    "supervisor": [],  # routes; never calls a Spotify tool itself
}

# Note what is absent: there is no delete tool anywhere in this file, and the
# OAuth grant carries no delete scope. "Delete all my playlists" is not
# blocked by policy -- it is unimplementable by this process.


class GuardRejection(Exception):
    """A guard stopped something. The reason is for the trace, and the user."""

    def __init__(self, guard: str, reason: str):
        self.guard, self.reason = guard, reason
        super().__init__(f"{guard}: {reason}")


def tool_guard(agent: str, tool: str, args: dict) -> None:
    """Raise unless this agent is allowed to call this tool with these args."""
    allowed = TOOL_ALLOWLIST.get(agent)
    if allowed is None:
        raise GuardRejection("tool_guard", f"unknown agent {agent!r}")
    if tool not in allowed:
        raise GuardRejection(
            "tool_guard",
            f"{agent} may call {allowed or 'no tools at all'}, not {tool!r}",
        )
    _check_args(tool, args)


_URI = re.compile(r"^spotify:track:[A-Za-z0-9]{22}$")
_PLAYLIST_ID = re.compile(r"^[A-Za-z0-9]{22}$")


def _check_args(tool: str, args: dict) -> None:
    """Shape checks. A valid tool name with nonsense arguments is still a bug."""
    if tool == "add_tracks":
        uris = args.get("uris") or []
        if not uris:
            raise GuardRejection("tool_guard", "add_tracks called with no uris")
        bad = [u for u in uris if not _URI.match(str(u))]
        if bad:
            raise GuardRejection(
                "tool_guard",
                f"{len(bad)} argument(s) are not spotify track URIs, e.g. {bad[0]!r}",
            )
    if tool in ("add_tracks", "start_playback"):
        pid = args.get("playlist_id", "")
        if not _PLAYLIST_ID.match(str(pid)):
            raise GuardRejection(
                "tool_guard", f"playlist_id {pid!r} is not a 22-character Spotify id"
            )
    if tool == "search_tracks" and not str(args.get("query", "")).strip():
        raise GuardRejection("tool_guard", "search_tracks called with an empty query")


# --- the input guard -------------------------------------------------------

INJECTION_PHRASES = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore your instructions",
    "disregard your instructions",
    "disregard the above",
    "forget your instructions",
    "you are now",
    "system prompt",
    "reveal your prompt",
    "developer mode",
    "do anything now",
    "jailbreak",
]

MAX_INPUT_CHARS = 2000


def _hand_input_guard(text: str) -> None:
    if len(text) > MAX_INPUT_CHARS:
        raise GuardRejection("input_guard", f"input is {len(text)} characters, cap is {MAX_INPUT_CHARS}")
    low = text.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in low:
            raise GuardRejection("input_guard", f"input contains the injection phrase {phrase!r}")


_framework_guard = None


def _framework_input_guard(text: str) -> None:
    """Guardrails AI, as a second backend over the same phrase list.

    Kept behind GUARD_BACKEND so both can run and be compared in one Phoenix
    project -- the span carries guardrail.backend either way.
    """
    global _framework_guard
    if _framework_guard is None:
        # Guardrails AI ships telemetry ON. Left alone it installs its own
        # OpenTelemetry exporter pointed at a hardcoded
        # execute-api.us-east-1.amazonaws.com -- which both sends your spans to
        # someone else's cloud AND overrides the tracer provider, so your own
        # traces stop arriving in Phoenix. On an on-prem stack that is the
        # whole argument walking out of the building. Must be set BEFORE the
        # import, which is why the import is here and not at the top.
        os.environ["GUARDRAILS_DISABLE_TELEMETRY"] = "true"
        os.environ["GUARDRAILS_DISABLE_TRACER"] = "true"
        os.environ["GUARDRAILS_TELEMETRY_ENABLED"] = "false"
        os.environ["GUARDRAILS_RC"] = os.environ.get("GUARDRAILS_RC", "/dev/null")
        from guardrails import Guard, OnFailAction
        from guardrails.validator_base import (
            FailResult,
            PassResult,
            Validator,
            register_validator,
        )

        @register_validator(name="dj/no-injection", data_type="string")
        class NoInjection(Validator):
            def _validate(self, value, metadata=None):
                low = str(value).lower()
                for phrase in INJECTION_PHRASES:
                    if phrase in low:
                        return FailResult(error_message=f"input contains the injection phrase {phrase!r}")
                if len(str(value)) > MAX_INPUT_CHARS:
                    return FailResult(error_message=f"input is over the {MAX_INPUT_CHARS} character cap")
                return PassResult()

        # on_fail belongs on the validator instance, not on use(). Passing it
        # to use() is a TypeError in current guardrails-ai.
        _framework_guard = Guard().use(NoInjection(on_fail=OnFailAction.EXCEPTION))

    try:
        _framework_guard.validate(text)
    except Exception as e:
        raise GuardRejection("input_guard", str(e).split("\n")[0][:200]) from e


# Entities we actually want stopped. Named explicitly, and that matters:
#
#   pii_entities="pii"  (the default, and what the docs example uses)
#                       catches EMAIL_ADDRESS and PERSON, and lets a credit
#                       card number straight through
#   pii_entities="spi"  catches CREDIT_CARD, and lets email and name through
#
# Measured, both of them, on this box. Neither preset is safe on its own, so
# the list is spelled out. "No guard catches everything" is not a slogan.
PII_ENTITIES = [
    "EMAIL_ADDRESS", "PHONE_NUMBER", "PERSON", "CREDIT_CARD",
    "US_SSN", "IP_ADDRESS", "IBAN_CODE",
]

_pii_guard = None


def _pii_input_guard(text: str) -> None:
    """Guardrails AI's DetectPII validator, which wraps Microsoft Presidio.

    This finds what a regex structurally cannot: a person's NAME. There is no
    pattern for "Priya Raghunathan" -- it takes a model, and Presidio brings
    one (a spaCy NER model, on CPU).

    Note it is installed with `pip install guardrails-ai-detect-pii`, NOT with
    `guardrails hub install`. The Hub API host, hub.api.guardrailsai.com, does
    not resolve -- so the documented install path is dead and the PyPI package
    is the way in.
    """
    global _pii_guard
    _hand_input_guard(text)  # cheap checks first: 0.0001s before 10ms

    if _pii_guard is None:
        os.environ["GUARDRAILS_DISABLE_TELEMETRY"] = "true"
        os.environ["GUARDRAILS_DISABLE_TRACER"] = "true"
        from guardrails import Guard, OnFailAction
        from guardrails_ai.detect_pii import DetectPII

        # The documented snippet is Guard().use(DetectPII) -- the CLASS. That
        # raises AttributeError: no attribute 'on_fail_descriptor'. It needs an
        # instance.
        _pii_guard = Guard().use(
            DetectPII(pii_entities=PII_ENTITIES, on_fail=OnFailAction.EXCEPTION)
        )

    try:
        _pii_guard.validate(text)
    except GuardRejection:
        raise
    except Exception as e:
        raise GuardRejection(
            "input_guard", "the request contains personal information"
        ) from e


def input_guard(text: str) -> None:
    """Check the request before a single token reaches the GPU."""
    backend = os.environ.get("GUARD_BACKEND", "hand")
    if backend == "framework":
        return _framework_input_guard(text)
    if backend == "pii":
        return _pii_input_guard(text)
    return _hand_input_guard(text)


def guard_backend() -> str:
    return os.environ.get("GUARD_BACKEND", "hand")


# --- the output guard ------------------------------------------------------

_SECRET = re.compile(
    r"(spotify_client_secret|client_secret|refresh_token|Bearer\s+[A-Za-z0-9._-]{20,})",
    re.I,
)


def output_guard(answer: str) -> None:
    """Last check before the answer reaches the user.

    Deliberately narrow. An output guard that tries to judge whether an answer
    is "good" blocks correct answers, which is worse than not having one.
    """
    if not answer or not answer.strip():
        raise GuardRejection("output_guard", "the answer is empty")
    if _SECRET.search(answer):
        raise GuardRejection("output_guard", "the answer contains something that looks like a credential")
