"""Model Context Protocol server over stdio (JSON-RPC 2.0, one message per line).

The caller here is a language model, whose context may contain injected text, so
the trust boundary is narrow by default:

* the model cannot choose a source: its writes are attributed to `agent_relay`;
* `forget` (irreversible) and `confirm` (marks a fact as verified) are only
  offered when the operator enables them.

Run: python -m cem mcp --database memory.db --tenant me [--allow-forget] [--allow-confirm]
"""
from __future__ import annotations

import json
import sys

from .api import MemoryTools
from .store import StaleMemory

RELAY_SOURCE = "agent_relay"
PROTOCOL = "2025-06-18"


def _schema(required: list[str], **properties) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


_S, _N, _B = {"type": "string"}, {"type": "number"}, {"type": "boolean"}
_ANY: dict = {}

TOOLS = {
    "memory_observe": ("observe", "Record a fact stated in the conversation.", _schema(
        ["subject", "relation", "value"], subject=_S, relation=_S, value=_ANY,
        modality={"type": "string", "enum": ["assert", "negate", "plan", "hypothetical", "reported_by_other"]},
        kind={"type": "string", "enum": ["state", "event", "plan"]})),
    "memory_ingest": ("ingest", "Extract and record facts from a passage of text.", _schema(["text"], text=_S)),
    "memory_recall": ("recall", "Retrieve memories with confidence, age and status.", _schema(
        ["query"], query=_S, as_of=_ANY, include_history=_B, k={"type": "integer", "minimum": 1, "maximum": 50})),
    "memory_why": ("why", "Explain the evidence or reasoning behind a memory.", _schema(["item_id"], item_id=_S)),
    "memory_derive": ("derive", "Store a conclusion. Every conclusion must cite its premises.", _schema(
        ["derived_id", "statement", "justifications"], derived_id=_S, statement=_S,
        justifications={"type": "array", "items": {"type": "object"}})),
    "memory_verify_needed": ("verify_needed", "Before acting, find out whether something must be re-checked.",
                             _schema(["beliefs"], beliefs={"type": "array"}, cost_error=_N, cost_verify=_N)),
}
OPTIONAL_TOOLS = {
    "forget": ("memory_forget", ("forget", "Permanently erase facts about a subject at the user's request.", _schema(
        ["subject"], subject=_S, relation=_S, value=_ANY, legal_basis=_S))),
    "confirm": ("memory_confirm", ("confirm", "Record the user's explicit answer to a verification question.",
                                   _schema(["subject", "relation", "value"], subject=_S, relation=_S, value=_ANY,
                                           confirmed=_B))),
}


class McpServer:
    def __init__(self, tools: MemoryTools, allow_forget: bool = False, allow_confirm: bool = False):
        self.tools = tools
        self.offered = dict(TOOLS)
        for name, allowed in (("forget", allow_forget), ("confirm", allow_confirm)):
            if allowed:
                key, spec = OPTIONAL_TOOLS[name]
                self.offered[key] = spec

    def call(self, name: str, arguments: dict) -> dict:
        if name not in self.offered:
            raise KeyError(f"unknown or disabled tool {name}")
        method, _, schema = self.offered[name]
        extra = set(arguments) - set(schema["properties"])
        missing = set(schema["required"]) - set(arguments)
        if extra or missing:
            raise ValueError(f"bad arguments: unexpected {sorted(extra)}, missing {sorted(missing)}")
        if method in ("observe", "ingest"):
            arguments = {**arguments, "source": RELAY_SOURCE}
        return getattr(self.tools, method)(**arguments)

    def handle(self, message: dict) -> dict | None:
        method, ident, params = message.get("method"), message.get("id"), message.get("params") or {}
        if ident is None:
            return None  # notification
        if method == "initialize":
            result = {"protocolVersion": params.get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                      "serverInfo": {"name": "chronoepistemic-memory", "version": "0.2.0"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": n, "description": d, "inputSchema": s}
                                for n, (_, d, s) in self.offered.items()]}
        elif method == "tools/call":
            try:
                output = self.call(params.get("name", ""), params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": json.dumps(output, default=str)}], "isError": False}
            except (KeyError, TypeError, ValueError, StaleMemory) as error:
                result = {"content": [{"type": "text", "text": str(error)}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"unknown method {method}"}}
        return {"jsonrpc": "2.0", "id": ident, "result": result}

    def serve(self, stdin=None, stdout=None) -> None:
        stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
        for line in stdin:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
                reply = self.handle(message) if isinstance(message, dict) else None
            except json.JSONDecodeError:
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            if reply is not None:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()
