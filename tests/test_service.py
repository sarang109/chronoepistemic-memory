"""Tool layer, stdio tool server, command line and (if installed) the HTTP API."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

from cem.__main__ import main
from cem.api import MemoryTools, to_days
from cem.ingest import agent_memory
from cem.mcp_server import McpServer

try:
    from fastapi.testclient import TestClient

    from cem.server import create_app, parse_tokens
except ImportError:
    TestClient = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tools():
    clock = [100.0]
    t = MemoryTools(agent_memory(), clock=lambda: clock[0])
    t.clock_box = clock
    return t


class TestTools(unittest.TestCase):
    def test_full_cycle(self):
        t = tools()
        t.ingest("I live in Oslo. I work at Acme.", "user_direct")
        t.derive("badge", "Post the badge to Oslo",
                 [{"premises": [{"subject": "user", "relation": "home_city", "value": "Oslo"}], "q": 0.95}])
        self.assertIn("Oslo", t.recall("where do I live")["context"])
        why = t.why("badge")
        self.assertEqual(why["justifications"][0]["premises"][0]["value"], "Oslo")
        self.assertEqual(t.why("slot:user|home_city")["evidence"][0]["value"], "Oslo")
        t.clock_box[0] += 600
        need = t.verify_needed(["badge"], cost_error=20)
        self.assertTrue(need["verify"])
        self.assertEqual(need["questions"][0]["relation"], "home_city")
        t.confirm("user", "home_city", "Oslo")
        self.assertFalse(t.verify_needed(["badge"], cost_error=5)["verify"])
        receipt = t.forget("user", "home_city")
        self.assertIn("der:badge", receipt["erased_nodes"])
        self.assertNotIn("Oslo", json.dumps(receipt))

    def test_unknown_relation_is_refused_and_iso_dates_work(self):
        with self.assertRaises(ValueError):
            tools().observe("u", "zzz", "x", "s")
        self.assertAlmostEqual(to_days("1970-01-11"), 10.0)
        self.assertAlmostEqual(to_days("1970-01-01T12:00:00Z"), 0.5)


def rpc(method, ident=1, **params):
    return {"jsonrpc": "2.0", "id": ident, "method": method, "params": params}


class TestToolServer(unittest.TestCase):
    def names(self, server):
        return {t["name"] for t in server.handle(rpc("tools/list"))["result"]["tools"]}

    def test_dangerous_tools_are_opt_in(self):
        self.assertFalse({"memory_forget", "memory_confirm"} & self.names(McpServer(tools())))
        enabled = McpServer(tools(), allow_forget=True, allow_confirm=True)
        self.assertTrue({"memory_forget", "memory_confirm"} <= self.names(enabled))
        reply = McpServer(tools()).handle(rpc("tools/call", name="memory_forget", arguments={"subject": "u"}))
        self.assertTrue(reply["result"]["isError"])

    def test_model_cannot_choose_its_source(self):
        server = McpServer(tools())
        args = {"subject": "user", "relation": "home_city", "value": "Rome"}
        bad = server.handle(rpc("tools/call", name="memory_observe", arguments={**args, "source": "verification"}))
        self.assertTrue(bad["result"]["isError"])
        good = server.handle(rpc("tools/call", name="memory_observe", arguments=args))
        self.assertEqual(json.loads(good["result"]["content"][0]["text"])["source"], "agent_relay")

    def test_stdio_protocol_end_to_end(self):
        lines = [rpc("initialize", 1, protocolVersion="2025-06-18"),
                 {"jsonrpc": "2.0", "method": "notifications/initialized"},
                 rpc("tools/call", 2, name="memory_ingest", arguments={"text": "I live in Oslo."}),
                 rpc("tools/call", 3, name="memory_recall", arguments={"query": "where do I live"}),
                 rpc("nope", 4)]
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run([sys.executable, "-m", "cem", "--database", os.path.join(d, "m.db"), "mcp"],
                                 input="\n".join(map(json.dumps, lines)) + "\nnot json\n", cwd=ROOT,
                                 capture_output=True, text=True, timeout=60, check=True).stdout
        replies = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3, 4, None])
        self.assertIn("Oslo", replies[2]["result"]["content"][0]["text"])
        self.assertEqual(replies[3]["error"]["code"], -32601)


class TestCommandLine(unittest.TestCase):
    def test_ingest_recall_why_forget(self):
        with tempfile.TemporaryDirectory() as d:
            db = ["--database", os.path.join(d, "m.db")]

            def run(*args):
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    self.assertEqual(main(db + list(args)), 0)
                return buffer.getvalue()

            run("ingest", "I live in Oslo.")
            self.assertIn("Oslo", run("recall", "where do I live"))
            self.assertIn("evidence", run("why", "slot:user|home_city"))
            run("forget", "user", "home_city")
            self.assertNotIn("Oslo", run("recall", "where do I live"))
            self.assertIn("rates_per_day", run("refit"))


@unittest.skipIf(TestClient is None, "install the 'service' and 'dev' extras to test the HTTP API")
class TestHttp(unittest.TestCase):
    A, B = "a" * 24, "b" * 24

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        app = create_app(os.path.join(self.dir.name, "m.db"), {self.A: "alice", self.B: "bob"})
        self.client = TestClient(app)
        self.client.__enter__()  # run startup and shutdown so connections are closed

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.dir.cleanup()

    def post(self, op, token, **body):
        return self.client.post(f"/v1/{op}", json=body, headers={"Authorization": f"Bearer {token}"})

    def test_auth_and_tenant_isolation(self):
        self.assertEqual(self.client.post("/v1/recall", json={"query": "x"}).status_code, 401)
        self.assertEqual(self.post("recall", "c" * 24, query="x").status_code, 401)
        self.assertEqual(self.post("ingest", self.A, text="I live in Oslo.", source="user_direct").status_code, 200)
        self.assertIn("Oslo", self.post("recall", self.A, query="live").json()["context"])
        self.assertEqual(self.post("recall", self.B, query="live").json()["items"], [])

    def test_errors(self):
        self.assertEqual(self.post("observe", self.A, subject="u").status_code, 422)
        self.assertEqual(self.post("why", self.A, item_id="missing").status_code, 404)
        self.assertEqual(self.post("recall", self.A, query="x", bogus=1).status_code, 422)

    def test_token_parsing(self):
        self.assertEqual(parse_tokens(f"{self.A}:t1, {self.B}:t2"), {self.A: "t1", self.B: "t2"})
        for bad in ("short:t", self.A, f"{self.A}:"):
            with self.assertRaises(ValueError):
                parse_tokens(bad)
        with self.assertRaises(ValueError):
            create_app("x.db", {})


if __name__ == "__main__":
    unittest.main()
