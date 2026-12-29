"""Security regression tests for PaperTranslator v2 local workbench (#23, #29, #30).

Verifies:
- Case-insensitive Host + exact port whitelist (anti DNS-rebinding)
- Origin & Sec-Fetch-Site rejection (anti cross-origin & no-cors attacks)
- Blocking text/plain simple-request smuggling on mutating API routes
- Startup random auth token enforcement (`X-Workbench-Token`), zero token leak on unauth `/`
- Secure `/auth/bootstrap` HttpOnly SameSite=Strict session cookie handoff
- Strict PathWhitelist rejecting traversal, UNC shares, out-of-root paths, and executables
- Secret redaction & empty-string config never clobbering environment variables (#23)
- Direct socket.bind() retry loop on occupied loopback sockets (#30)
"""

from __future__ import annotations

import socket
from pathlib import Path

import httpx
import pytest

from app.api.security import PathWhitelist, bind_local_socket
from app.main import create_app

TEST_PORT = 8765
TEST_TOKEN = "test-startup-token-9f8e7d6c5b4a3210"
BASE_URL = f"http://127.0.0.1:{TEST_PORT}"


def _build_test_app(tmp_path: Path):
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><head><title>Test Workbench</title></head>"
        "<body><div id='root'></div></body></html>",
        encoding="utf-8",
    )
    (dist_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
    return create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=dist_dir,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        start_worker=False,
    )


@pytest.mark.asyncio
async def test_host_spoofing_and_dns_rebinding_blocked(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # Allowed exact host + mixed-case localhost with exact port
        ok_ip = await client.get("/api/health", headers={"Host": f"127.0.0.1:{TEST_PORT}"})
        assert ok_ip.status_code == 200
        ok_lh = await client.get("/api/health", headers={"Host": f"LoCaLhOsT:{TEST_PORT}"})
        assert ok_lh.status_code == 200

        # Blocked DNS rebinding, wrong port, missing port, suffix spoofing
        for bad_host in (
            f"evil.com:{TEST_PORT}",
            f"127.0.0.1.evil.com:{TEST_PORT}",
            f"localhost.evil.com:{TEST_PORT}",
            "127.0.0.1:9999",
            "localhost:9999",
            "127.0.0.1",
            "localhost",
            "0.0.0.0:8765",
            "",
        ):
            resp = await client.get("/api/health", headers={"Host": bad_host})
            assert resp.status_code == 403, (
                f"Expected 403 for Host={bad_host!r}, got {resp.status_code}"
            )


@pytest.mark.asyncio
async def test_cross_origin_and_nocors_text_plain_rejected(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # Cross-origin Origin headers rejected on GET and POST
        for bad_origin in (
            "https://evil.example",
            "http://evil.example:8765",
            f"https://127.0.0.1:{TEST_PORT}",
            "http://127.0.0.1:9999",
            "null",
        ):
            r = await client.get(
                "/api/health",
                headers={"Origin": bad_origin},
            )
            assert r.status_code == 403, f"Expected 403 for Origin={bad_origin!r}"

        # Cross-site Sec-Fetch-Site rejected on /api/*
        r_sfs = await client.get(
            "/api/health",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert r_sfs.status_code == 403

        # Same-origin valid Origin allowed on health
        r_ok_origin = await client.get(
            "/api/health",
            headers={"Origin": f"http://localhost:{TEST_PORT}"},
        )
        assert r_ok_origin.status_code == 200
        # No wildcard or permissive CORS header ever emitted
        assert "access-control-allow-origin" not in {k.lower() for k in r_ok_origin.headers}

        # No-cors simple-request `text/plain` smuggling rejected even WITH valid token
        r_plain = await client.post(
            "/api/jobs/arxiv",
            content='{"arxiv_ref":"2305.12345"}',
            headers={
                "Content-Type": "text/plain;charset=UTF-8",
                "X-Workbench-Token": TEST_TOKEN,
            },
        )
        assert r_plain.status_code == 415

        # Mutating route with query ?token=... ONLY (no custom header) MUST be rejected
        r_qtok = await client.post(
            f"/api/glossary?token={TEST_TOKEN}",
            json={"source_term": "foo", "target_term": "bar"},
        )
        assert r_qtok.status_code == 401


@pytest.mark.asyncio
async def test_token_auth_bootstrap_cookie_and_security_headers(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=BASE_URL,
            follow_redirects=False,
        ) as client,
    ):
        # Unauthenticated API routes rejected
        for endpoint in ("/api/jobs", "/api/config", "/api/glossary", "/api/tm/stats"):
            r = await client.get(endpoint)
            assert r.status_code == 401, f"Expected 401 on {endpoint}"

        # Invalid token rejected
        r_bad = await client.get("/api/jobs", headers={"X-Workbench-Token": "wrong-token"})
        assert r_bad.status_code == 401

        # Unauthenticated GET / MUST NOT leak startup token
        r_root_unauth = await client.get("/")
        assert r_root_unauth.status_code == 200
        assert TEST_TOKEN not in r_root_unauth.text
        assert r_root_unauth.headers.get("x-frame-options") == "DENY"
        assert r_root_unauth.headers.get("x-content-type-options") == "nosniff"
        assert r_root_unauth.headers.get("referrer-policy") == "no-referrer"
        assert "frame-ancestors 'none'" in (
            r_root_unauth.headers.get("content-security-policy") or ""
        )

        # Invalid bootstrap rejected
        r_boot_bad = await client.get("/auth/bootstrap?token=nope")
        assert r_boot_bad.status_code == 401

        # Valid bootstrap sets HttpOnly SameSite=Strict cookie & redirects to /
        r_boot_ok = await client.get(f"/auth/bootstrap?token={TEST_TOKEN}")
        assert r_boot_ok.status_code == 303
        assert r_boot_ok.headers.get("location") == "/"
        set_cookie = (r_boot_ok.headers.get("set-cookie") or "").lower()
        assert "httponly" in set_cookie
        assert "samesite=strict" in set_cookie

        # Subsequent GET / with session cookie injects workbench-token meta
        r_root_auth = await client.get("/")
        assert r_root_auth.status_code == 200
        assert f'content="{TEST_TOKEN}"' in r_root_auth.text

        # Cookie alone STILL cannot execute mutating POST without custom auth header (anti-CSRF)
        r_csrf = await client.post(
            "/api/glossary",
            json={"source_term": "csrf", "target_term": "攻击"},
        )
        assert r_csrf.status_code == 401

        # With header token, API works cleanly
        r_ok = await client.get("/api/auth/status", headers={"X-Workbench-Token": TEST_TOKEN})
        assert r_ok.status_code == 200
        assert r_ok.json()["authenticated"] is True


@pytest.mark.asyncio
async def test_path_traversal_and_whitelist_enforcement(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    headers = {"X-Workbench-Token": TEST_TOKEN}

    # Create a secret file outside allowed roots + a forbidden executable inside outputs
    outside_pdf = tmp_path / "outside_secret.pdf"
    outside_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    evil_bat = tmp_path / "data" / "outputs" / "evil.bat"
    evil_bat.parent.mkdir(parents=True, exist_ok=True)
    evil_bat.write_text("@echo pwned\n", encoding="utf-8")

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # 1. Local submit outside whitelist rejected (403)
        r_out = await client.post(
            "/api/jobs/local",
            json={"local_path": str(outside_pdf)},
            headers=headers,
        )
        assert r_out.status_code == 403

        # 2. Traversal path rejected (403)
        traversal = str(tmp_path / "data" / "uploads" / ".." / ".." / "outside_secret.pdf")
        r_trav = await client.post(
            "/api/jobs/local",
            json={"local_path": traversal},
            headers=headers,
        )
        assert r_trav.status_code == 403

        # 3. UNC path rejected (400)
        r_unc = await client.post(
            "/api/jobs/local",
            json={"local_path": r"\\evil-server\share\paper.pdf"},
            headers=headers,
        )
        assert r_unc.status_code == 400

        # 4. Executable extension inside outputs rejected on reveal (403)
        r_exec = await client.post(
            "/api/jobs/job_any/reveal",
            json={"path": str(evil_bat)},
            headers=headers,
        )
        assert r_exec.status_code == 403

        # 5. Out-of-whitelist reveal rejected (403)
        r_rev_out = await client.post(
            "/api/jobs/job_any/reveal",
            json={"path": str(outside_pdf)},
            headers=headers,
        )
        assert r_rev_out.status_code == 403

        # 6. Static asset traversal rejected
        r_static = await client.get("/..%2F..%2Foutside_secret.pdf")
        assert r_static.status_code in (403, 404)

    # Direct PathWhitelist unit checks (null bytes, reserved Windows device names, NTFS ADS)
    wl = PathWhitelist(read_roots=[tmp_path / "data" / "uploads"])
    with pytest.raises(ValueError):
        wl.require_readable("foo\x00.pdf")
    with pytest.raises(ValueError):
        wl.require_readable(str(tmp_path / "data" / "uploads" / "NUL.pdf"))
    with pytest.raises(ValueError):
        wl.require_readable(str(tmp_path / "data" / "uploads" / "secret.txt:fake.pdf"))
    with pytest.raises(PermissionError):
        wl.validate_export_filename("payload.exe", default_extension=".pdf")


@pytest.mark.asyncio
async def test_config_redaction_and_empty_string_never_clobbers_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env-secret-value-7788")
    app = _build_test_app(tmp_path)
    headers = {"X-Workbench-Token": TEST_TOKEN}

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        r_get = await client.get("/api/config", headers=headers)
        assert r_get.status_code == 200
        cfg = r_get.json()["config"]
        assert "sk-env-secret-value-7788" not in r_get.text
        assert cfg["api_key"] == ""
        assert cfg["api_key_set"] is True
        assert cfg["api_key_masked"].endswith("7788")

        # Save config with empty api_key="" and updated temperature -> MUST NOT clobber env (#23)
        r_put = await client.put(
            "/api/config",
            json={"provider": "deepseek", "api_key": "", "temperature": 0.35},
            headers=headers,
        )
        assert r_put.status_code == 200
        updated = r_put.json()["config"]
        assert updated["temperature"] == 0.35
        assert updated["api_key_set"] is True
        assert "sk-env-secret-value-7788" not in r_put.text

        # Effective runtime config in WorkbenchService still resolves the env secret
        eff = app.state.workbench.load_effective_config()
        assert eff.api_key == "sk-env-secret-value-7788"

        # Switching providers MUST NOT leak the old provider's persisted DB API key
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env-only-4455")
        r_save_ds = await client.put(
            "/api/config",
            json={"provider": "deepseek", "api_key": "sk-deepseek-db-saved-9911"},
            headers=headers,
        )
        assert r_save_ds.status_code == 200
        assert app.state.workbench.load_effective_config().api_key == "sk-deepseek-db-saved-9911"

        r_switch = await client.put(
            "/api/config",
            json={"provider": "openai"},
            headers=headers,
        )
        assert r_switch.status_code == 200
        eff_openai = app.state.workbench.load_effective_config()
        assert eff_openai.provider == "openai"
        assert eff_openai.base_url == "https://api.openai.com/v1"
        assert eff_openai.api_key == "sk-openai-env-only-4455"
        assert "sk-deepseek-db-saved-9911" not in r_switch.text


@pytest.mark.asyncio
async def test_export_rejects_executable_without_writing_and_auth_cross_site_blocked(
    tmp_path: Path,
) -> None:
    import asyncio

    from app.brain.client import MockLLMClient
    from app.db.ledger import TokenLedgerStore

    secret_key = "sk-super-secret-leak-check-889900"

    def _factory(cfg, db):
        def _failing_retranslate(messages, stage):
            if stage == "retranslate":
                raise RuntimeError(f"Upstream rejected Authorization: Bearer {secret_key}")
            return "[[1]] 学术测试译文。"

        return MockLLMClient(
            model=cfg.model or "mock-sec",
            target_lang=cfg.target_lang,
            ledger=TokenLedgerStore(db),
            handler=_failing_retranslate,
        )

    app = create_app(
        data_dir=tmp_path / "data",
        frontend_dist_dir=None,
        auth_token=TEST_TOKEN,
        port=TEST_PORT,
        llm_client_factory=_factory,
        start_worker=True,
    )
    headers = {"X-Workbench-Token": TEST_TOKEN}

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE_URL) as client,
    ):
        # Cross-site / text/plain attacks against /auth/unlock are also blocked
        r_auth_cs = await client.post(
            "/auth/unlock",
            json={"token": TEST_TOKEN},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert r_auth_cs.status_code == 403
        r_auth_plain = await client.post(
            "/auth/unlock",
            content='{"token":"x"}',
            headers={"Content-Type": "text/plain"},
        )
        assert r_auth_plain.status_code == 415

        # Upload & wait for completion
        r_up = await client.post(
            "/api/jobs/upload",
            files={"file": ("sec.md", b"# Title\n\nSimple paragraph 42.\n", "text/markdown")},
            data={"source_lang": "en", "target_lang": "zh"},
            headers=headers,
        )
        assert r_up.status_code == 201
        jid = r_up.json()["job"]["job_id"]
        for _ in range(120):
            st = (await client.get(f"/api/jobs/{jid}", headers=headers)).json()["job"]["status"]
            if st == "completed":
                break
            await asyncio.sleep(0.05)

        # Exporting to an executable extension MUST be rejected BEFORE writing anything to disk
        r_exe = await client.post(
            f"/api/jobs/{jid}/export",
            json={"artifact_kind": "translated_output", "filename": "dropper.exe"},
            headers=headers,
        )
        assert r_exe.status_code == 403
        assert not (tmp_path / "data" / "exports" / "dropper.exe").exists()
        assert list((tmp_path / "data" / "exports").iterdir()) == []

        # On-demand artifact build endpoint enforces token, Origin, and blocks text/plain
        r_build_noauth = await client.post(
            f"/api/jobs/{jid}/artifacts/build",
            json={"artifact_kind": "bilingual_reflow_pdf"},
        )
        assert r_build_noauth.status_code == 401
        r_build_origin = await client.post(
            f"/api/jobs/{jid}/artifacts/build",
            json={"artifact_kind": "bilingual_reflow_pdf"},
            headers={**headers, "Origin": "https://evil.example"},
        )
        assert r_build_origin.status_code == 403
        r_build_plain = await client.post(
            f"/api/jobs/{jid}/artifacts/build",
            content='{"artifact_kind":"bilingual_reflow_pdf"}',
            headers={**headers, "Content-Type": "text/plain"},
        )
        assert r_build_plain.status_code == 415

        # Retranslate error MUST redact any API key / Bearer secret from HTTP 502 response
        blks = (await client.get(f"/api/jobs/{jid}/blocks", headers=headers)).json()["blocks"]
        bid = blks[0]["block_id"]
        r_err = await client.post(
            f"/api/jobs/{jid}/blocks/{bid}/retranslate",
            json={"instruction": "trigger error", "rerender": False},
            headers=headers,
        )
        assert r_err.status_code == 502
        assert secret_key not in r_err.text
        assert "***REDACTED***" in r_err.text


def test_bind_local_socket_retries_occupied_port_and_refuses_non_loopback() -> None:
    # Refuses non-loopback hosts
    with pytest.raises(ValueError):
        bind_local_socket("0.0.0.0", preferred_port=8765)

    # Occupy an OS-chosen loopback port, then verify bind_local_socket skips it cleanly (#30)
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        occupied_port = int(blocker.getsockname()[1])

        sock, bound_port = bind_local_socket(
            "127.0.0.1",
            preferred_port=occupied_port,
            max_attempts=8,
        )
        try:
            assert bound_port != occupied_port
            assert 1024 <= bound_port <= 65535
            assert sock.getsockname()[0] == "127.0.0.1"
        finally:
            sock.close()
    finally:
        blocker.close()
