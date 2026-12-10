"""HTTP service (FastAPI).  Run:

    CEM_API_TOKENS="long-random-token:tenant-a" CEM_DATABASE=memory.db python -m cem serve

The tenant is determined by the bearer token and never taken from the request,
so one client cannot read or erase another's memory.
"""
from __future__ import annotations

import contextlib
import hmac
import os
import threading

from fastapi import Body, Depends, FastAPI, Header, HTTPException

from .api import MemoryTools
from .store import StaleMemory, Store

OPERATIONS = ("observe", "ingest", "recall", "why", "derive", "forget", "verify_needed", "confirm")


def parse_tokens(spec: str) -> dict[str, str]:
    """"token:tenant,token:tenant" -> {token: tenant}; short tokens are refused."""
    out = {}
    for pair in filter(None, (p.strip() for p in spec.split(","))):
        token, _, tenant = pair.partition(":")
        if len(token) < 16 or not tenant:
            raise ValueError("each entry must be <token of 16+ characters>:<tenant>")
        out[token] = tenant
    return out


def create_app(database: str, tokens: dict[str, str]) -> FastAPI:
    if not tokens:
        raise ValueError("at least one API token is required")
    stores: list[Store] = []

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        for store in stores:
            store.close()

    app = FastAPI(title="chronoepistemic-memory", version="0.2.0", lifespan=lifespan)
    app.state.stores = stores
    tenants: dict[str, tuple[MemoryTools, threading.Lock]] = {}
    registry = threading.Lock()

    def tenant_of(authorization: str = Header(default="")) -> str:
        scheme, _, presented = authorization.partition(" ")
        found = None
        for token, tenant in tokens.items():  # compare against every token in constant time
            if hmac.compare_digest(token.encode(), presented.encode()):
                found = tenant
        if scheme.lower() != "bearer" or found is None:
            raise HTTPException(401, "missing or invalid bearer token")
        return found

    def tools_for(tenant: str):
        with registry:
            if tenant not in tenants:
                store = Store.connect(database)  # one connection per tenant, used under its lock
                stores.append(store)
                tenants[tenant] = (MemoryTools.for_store(store, tenant), threading.Lock())
            return tenants[tenant]

    def endpoint(operation: str):
        def handle(payload: dict = Body(default={}), tenant: str = Depends(tenant_of)):
            tools, lock = tools_for(tenant)
            with lock:
                try:
                    return getattr(tools, operation)(**payload)
                except StaleMemory as error:  # raced with another process; the next request reloads
                    raise HTTPException(409, str(error)) from None
                except (TypeError, ValueError) as error:
                    raise HTTPException(422, str(error)) from None
                except KeyError as error:
                    raise HTTPException(404, str(error)) from None
        return handle

    for operation in OPERATIONS:
        app.post(f"/v1/{operation}", name=operation)(endpoint(operation))

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    return app


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    app = create_app(os.environ.get("CEM_DATABASE", "memory.db"), parse_tokens(os.environ.get("CEM_API_TOKENS", "")))
    uvicorn.run(app, host=host, port=port)
