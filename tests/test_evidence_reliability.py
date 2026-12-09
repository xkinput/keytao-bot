"""Regressions for external evidence-source reliability.

Production (2026-12-02..09) showed Wikipedia 429s, so.com 503 retries and a
search breaker whose half-open probe failed on a no-network host gate. These
tests pin the shared fetch funnel against mocked HTTP responses only.
"""

import asyncio
import importlib
import importlib.util
import ipaddress
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch


def _real_httpx():
    """Other suites install an empty ``httpx`` stub at import; bypass it."""
    current = sys.modules.get("httpx")
    if current is not None and hasattr(current, "AsyncClient"):
        return current
    saved = sys.modules.pop("httpx", None)
    try:
        return importlib.import_module("httpx")
    finally:
        if saved is not None:
            sys.modules["httpx"] = saved


httpx = _real_httpx()

from keytao_bot.utils import keytao_review as review  # noqa: E402

http_client = review.http_client


def _load_web_tools():
    path = Path(__file__).resolve().parents[1] / "keytao_bot/skills/web-search/tools.py"
    spec = importlib.util.spec_from_file_location("evidence_reliability_web_tools", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with patch.dict(sys.modules, {"httpx": httpx}):
        spec.loader.exec_module(module)
    return module


web = _load_web_tools()


def _response(status, headers=None, text=""):
    return SimpleNamespace(
        status_code=status,
        is_success=200 <= status < 300,
        text=text,
        headers=httpx.Headers(headers or {}),
    )


class _RealHttpxMixin:
    def setUp(self):
        super().setUp()
        pinned = patch.dict(sys.modules, {"httpx": httpx})
        pinned.start()
        self.addCleanup(pinned.stop)


class _ReviewStateMixin(_RealHttpxMixin):
    def setUp(self):
        super().setUp()
        review._clear_review_caches()
        self.addCleanup(review._clear_review_caches)


class RetryAfterTests(_RealHttpxMixin, unittest.IsolatedAsyncioTestCase):
    async def test_short_retry_after_is_honoured(self):
        responses = [_response(503, {"Retry-After": "2"}), _response(200)]

        async def request():
            return responses.pop(0)

        with patch.object(http_client.asyncio, "sleep", new=AsyncMock()) as sleep:
            result = await http_client.request_with_retries(
                request, method="GET", url="/x", retry_statuses=(503,),
            )
        self.assertEqual(result.status_code, 200)
        self.assertGreaterEqual(sleep.await_args.args[0], 2.0)

    async def test_long_retry_after_returns_without_retrying(self):
        calls = 0

        async def request():
            nonlocal calls
            calls += 1
            return _response(429, {"Retry-After": "120"})

        with patch.object(http_client.asyncio, "sleep", new=AsyncMock()) as sleep:
            result = await http_client.request_with_retries(
                request, method="GET", url="/x", retry_statuses=(429,),
            )
        self.assertEqual(result.status_code, 429)
        self.assertEqual(calls, 1)
        sleep.assert_not_awaited()


class EvidenceHostCooldownTests(_ReviewStateMixin, unittest.IsolatedAsyncioTestCase):
    async def test_429_retry_after_gates_host_without_second_request(self):
        now = [1000.0]
        fetch = AsyncMock(return_value=_response(429, {"Retry-After": "120"}))
        with patch.object(review.http_client, "guarded_fetch", fetch), \
             patch.object(review.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(http_client.asyncio, "sleep", new=AsyncMock()) as sleep:
            first = await review._fetch_review_url("https://zh.wikipedia.org/wiki/A")
            self.assertEqual(first.status_code, 429)
            with self.assertRaises(http_client.HostCooldownError):
                await review._fetch_review_url("https://zh.wikipedia.org/wiki/B")
            self.assertEqual(fetch.await_count, 1)
            sleep.assert_not_awaited()
            now[0] += 121
            fetch.return_value = _response(200)
            await review._fetch_review_url("https://zh.wikipedia.org/wiki/B")
        self.assertEqual(fetch.await_count, 2)

    async def test_503_without_header_backs_off_and_never_reads_as_absent(self):
        fetch = AsyncMock(return_value=_response(503))
        with patch.object(review.http_client, "guarded_fetch", fetch), \
             patch.object(http_client.asyncio, "sleep", new=AsyncMock()):
            first = await review._fetch_text("https://www.so.com/s?q=a")
            gated = await review._fetch_text("https://www.so.com/s?q=b")
        self.assertEqual(fetch.await_count, 1)
        self.assertEqual(first.lookup_status, "errored")
        self.assertEqual(gated.lookup_status, "timed_out")
        self.assertFalse(gated)

    async def test_wikimedia_fetches_run_one_at_a_time(self):
        in_flight = 0
        peak = 0

        async def fetch(*args, **kwargs):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            for _ in range(3):
                await asyncio.sleep(0)
            in_flight -= 1
            return _response(200)

        with patch.object(review.http_client, "guarded_fetch", fetch):
            await asyncio.gather(*(
                review._fetch_review_url(f"https://zh.wikipedia.org/wiki/{index}")
                for index in range(4)
            ))
        self.assertEqual(peak, 1)


class HostCooldownRaceTests(_ReviewStateMixin, unittest.IsolatedAsyncioTestCase):
    async def test_queued_wikimedia_requests_stop_after_429(self):
        sent = []

        async def fetch(url, **kwargs):
            sent.append(url)
            await asyncio.sleep(0)
            if len(sent) == 1:
                return _response(429, {"Retry-After": "120"})
            return _response(200)

        with patch.object(review.http_client, "guarded_fetch", fetch):
            results = await asyncio.gather(*(
                review._fetch_review_url(f"https://zh.wikipedia.org/wiki/{index}")
                for index in range(4)
            ), return_exceptions=True)

        self.assertEqual(len(sent), 1)
        self.assertEqual(results[0].status_code, 429)
        self.assertTrue(all(
            isinstance(result, http_client.HostCooldownError) for result in results[1:]
        ))
        with self.assertRaises(http_client.HostCooldownError):
            await review._fetch_review_url("https://zh.wikipedia.org/wiki/later")

    async def test_request_sent_before_429_cannot_clear_the_cooldown(self):
        for late_outcome in ("ok", "timeout", "error"):
            with self.subTest(late_outcome=late_outcome):
                review._clear_review_caches()
                release = asyncio.Event()
                sent = []

                async def fetch(url, **kwargs):
                    sent.append(url)
                    if url.endswith("early"):
                        await release.wait()
                        if late_outcome == "timeout":
                            raise TimeoutError("late timeout")
                        if late_outcome == "error":
                            raise RuntimeError("late failure")
                        return _response(200)
                    return _response(429, {"Retry-After": "120"})

                with patch.object(review.http_client, "guarded_fetch", fetch):
                    early = asyncio.create_task(
                        review._fetch_review_url("https://www.so.com/s?q=early")
                    )
                    for _ in range(3):
                        await asyncio.sleep(0)
                    throttled = await review._fetch_review_url("https://www.so.com/s?q=429")
                    self.assertEqual(throttled.status_code, 429)
                    release.set()
                    await asyncio.gather(early, return_exceptions=True)
                    with self.assertRaises(http_client.HostCooldownError):
                        await review._fetch_review_url("https://www.so.com/s?q=after")
                self.assertEqual(len(sent), 2)


class WikimediaUserAgentTests(_RealHttpxMixin, unittest.IsolatedAsyncioTestCase):
    async def test_wikimedia_gets_descriptive_agent_and_others_keep_browser_agent(self):
        seen = {}

        class _Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"ok"

        def handler(request):
            seen[request.headers["host"]] = request.headers["user-agent"]
            return httpx.Response(200, stream=_Body())

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            headers={"User-Agent": http_client.EXTERNAL_USER_AGENT},
        )
        self.addAsyncCleanup(client.aclose)
        with patch.object(http_client, "get_guarded_client", AsyncMock(return_value=client)), \
             patch.object(
                 http_client,
                 "resolve_validated_addresses",
                 AsyncMock(return_value=[ipaddress.ip_address("93.184.216.34")]),
             ):
            await http_client.guarded_fetch("https://zh.wikipedia.org/wiki/%E6%B5%8B")
            await http_client.guarded_fetch("https://www.so.com/s?q=a")

        wiki_agent = seen["zh.wikipedia.org"]
        self.assertTrue(wiki_agent.startswith("KeyTaoBot/"), wiki_agent)
        self.assertIn("https://", wiki_agent)
        self.assertNotIn("Mozilla", wiki_agent)
        self.assertEqual(seen["www.so.com"], http_client.EXTERNAL_USER_AGENT)


class GatedSearchBackendTests(_ReviewStateMixin, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        for target, name, value in (
            (web, "_SEARCH_BACKEND_HEALTH", {}),
            (web, "_LAST_BACKEND_STATUS", {}),
        ):
            active = patch.object(target, name, value)
            active.start()
            self.addCleanup(active.stop)
        active = patch.object(web, "_exa_api_key", return_value=None)
        active.start()
        self.addCleanup(active.stop)

    async def test_gated_host_does_not_burn_half_open_probe(self):
        health = web._SearchBackendHealth()
        health.state = "open"
        health.failures = 3
        health.open_until = web.monotonic() - 1
        web._SEARCH_BACKEND_HEALTH["so360"] = health

        async def search(provider, query, max_results):
            if provider == "so360":
                raise http_client.HostCooldownError("www.so.com")
            return [{"title": "t", "url": f"https://{provider}.example/a", "snippet": "s"}]

        with patch.object(web, "_search_with_provider", search):
            result = await web.web_search("测试 拼音", max_results=1)

        self.assertTrue(result["success"])
        self.assertEqual(health.failures, 3)
        self.assertNotEqual(health.state, "half_open")
        self.assertIsNotNone(web._acquire_search_backend("so360"))
        so360 = [item for item in result["attempts"] if item["backend"] == "so360"]
        self.assertEqual(so360[0]["status"], "skipped")


class CommonnessFallbackSingleFlightTests(_ReviewStateMixin, unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_and_timed_out_callers_share_one_lookup(self):
        release = asyncio.Event()
        entity = AsyncMock()

        async def slow_entity(word):
            await release.wait()
            return {"accepted": True, "word": word, "score": 1.0, "hits": []}

        entity.side_effect = slow_entity
        with patch.object(review, "_estimate_entity_knowledge_signal", entity):
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    review._estimate_word_commonness_web_fallback("测词"), timeout=0.01,
                )
            waiters = asyncio.gather(
                review._estimate_word_commonness_web_fallback("测词"),
                review._estimate_word_commonness_web_fallback("测词"),
            )
            await asyncio.sleep(0)
            release.set()
            first, second = await waiters
            cached = await review._estimate_word_commonness_web_fallback("测词")

        self.assertEqual(entity.await_count, 1)
        self.assertTrue(first["success"])
        self.assertEqual(first, second)
        self.assertEqual(cached, first)

    async def test_degraded_search_result_is_cached_briefly(self):
        degraded = review._LookupResults([], lookup_status="timed_out")
        with patch.object(
            review, "_estimate_entity_knowledge_signal",
            AsyncMock(return_value={"accepted": False}),
        ), patch.object(
            review, "collect_pronunciation_evidence_limited",
            AsyncMock(return_value={"success": False, "lookupComplete": False}),
        ), patch.object(review, "_search_web", AsyncMock(return_value=degraded)), \
             patch.object(review.time, "monotonic", return_value=1000.0):
            await review._estimate_word_commonness_web_fallback("测词")
        expires_at, _value = review._review_cache[("测词", "commonness_web")]
        self.assertLessEqual(expires_at - 1000.0, review.REVIEW_DEGRADED_CACHE_TTL_SECONDS)
        self.assertLess(
            review.REVIEW_DEGRADED_CACHE_TTL_SECONDS, review.REVIEW_CACHE_TTL_SECONDS,
        )


if __name__ == "__main__":
    unittest.main()
