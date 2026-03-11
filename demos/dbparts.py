#!.venv/bin/python
"""
demos/dbparts.py
────────────────
Constructing a database session from raw str and int primitives.

The type chain is:

    str (host, password)  ──┐
    int (port)            ──┤→  Credentials  →  PoolConfig  →  ConnectionPool  →  DatabaseSession
    int (pool_size)       ──┘

A second, shorter path also exists:

    str (host, password)  ──┐
    int (port)            ──┴→  DirectConnection  →  DatabaseSession

enumerate_paths() discovers both derivations and ranks them by cost.
This demonstrates that the container is doing backward proof search:
the same goal type (DatabaseSession) has multiple valid proofs.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass
from inject import injectable, Container

# ── domain types ─────────────────────────────────────────────────────────────

@dataclass
class Credentials:
    host: str
    port: int
    password: str
    def __repr__(self): return f"Credentials({self.host}:{self.port})"

@dataclass
class PoolConfig:
    credentials: Credentials
    pool_size: int
    def __repr__(self): return f"PoolConfig(size={self.pool_size})"

@dataclass
class ConnectionPool:
    config: PoolConfig
    def __repr__(self): return f"ConnectionPool({self.config})"

@dataclass
class DirectConnection:
    credentials: Credentials
    def __repr__(self): return f"DirectConnection({self.credentials})"

@dataclass
class DatabaseSession:
    source: str
    url: str
    def __repr__(self): return f"DatabaseSession(via={self.source!r}, url={self.url!r})"


# ── providers (each is a constructor / inference rule) ────────────────────────

@injectable
def make_credentials(host: str, password: str, port: int) -> Credentials:
    "Database credentials — host, port, and password."
    return Credentials(host=host, port=port, password=password)

@injectable
def make_pool_config(credentials: Credentials, pool_size: int) -> PoolConfig:
    "Connection pool configuration — credentials and pool size."
    return PoolConfig(credentials=credentials, pool_size=pool_size)

@injectable
def make_pool(config: PoolConfig) -> ConnectionPool:
    "Managed connection pool — reuses connections, supports transactions."
    return ConnectionPool(config=config)

@injectable
def make_session_from_pool(pool: ConnectionPool) -> DatabaseSession:
    "Production session via the managed connection pool."
    cfg = pool.config
    url = f"postgres://{cfg.credentials.host}:{cfg.credentials.port}/db"
    return DatabaseSession(source="pool", url=url)

@injectable
def make_direct_connection(credentials: Credentials) -> DirectConnection:
    "Direct connection — lightweight, no pooling. Good for scripts."
    return DirectConnection(credentials=credentials)

@injectable
def make_session_from_direct(conn: DirectConnection) -> DatabaseSession:
    "Lightweight session via a direct (non-pooled) connection."
    url = f"postgres://{conn.credentials.host}:{conn.credentials.port}/db"
    return DatabaseSession(source="direct", url=url)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("══ db_from_primitives ══════════════════════════════════════════════\n")

    c = Container(use_global=False)
    c.register(
        make_credentials, make_pool_config, make_pool,
        make_session_from_pool, make_direct_connection, make_session_from_direct,
    )
    c.seed(
        host="db.prod.example.com",
        password="s3cr3t",
        port=5432,
        pool_size=10,
    )

    # ── Single resolution (greedy — picks the highest-scoring path) ───────────
    print("── Single resolution (greedy) ───────────────────────────────────────")
    c.context("production database session managed pool transactions")
    session = c.get(DatabaseSession)
    print(f"  {session}\n")

    # ── Enumerate all valid proof paths ───────────────────────────────────────
    print("── All proof paths (ranked by cost) ────────────────────────────────")
    c2 = Container(use_global=False, cache=False)
    c2.register(
        make_credentials, make_pool_config, make_pool,
        make_session_from_pool, make_direct_connection, make_session_from_direct,
    )
    c2.seed(
        host="db.prod.example.com",
        password="s3cr3t",
        port=5432,
        pool_size=10,
    )

    paths = c2.enumerate_paths(DatabaseSession)
    for i, path in enumerate(paths, 1):
        print(f"  path {i}: {path.show()}")

    print()
    assert len(paths) == 2, f"expected 2 proofs, got {len(paths)}"
    sources = {p.result.source for p in paths}
    assert sources == {"pool", "direct"}, f"expected both sources, got {sources}"
    print("  ✓ two distinct proofs of DatabaseSession found")
    print("  ✓ pool path and direct path both valid")


if __name__ == "__main__":
    main()
