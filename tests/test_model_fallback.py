"""How a Gemini call survives an overloaded model, a rate limit or a timeout."""
import httpx
import pytest

from backend_api.app import chat, llm

MODELS = ["primary", "fallback"]


def _error(code, message):
    cls = llm.errors.ClientError if code < 500 else llm.errors.ServerError
    return cls(code, {"error": {"code": code, "message": message}})


@pytest.fixture
def model(monkeypatch):
    """Scripted replies per model: an exception to raise or a string to return, consumed in order."""
    script, calls, pauses = {}, [], []

    def call(api_key, name, prompt, config, timeout_seconds):
        calls.append((name, timeout_seconds))
        reply = script[name].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm, "_call_model", call)
    monkeypatch.setattr(llm, "_cooling_until", {})
    monkeypatch.setattr(llm, "_resting_until", {})
    monkeypatch.setattr(llm, "_token_budget", {})

    class Pacer:
        def wait(self):
            pass

        def pause(self, seconds):
            pauses.append(seconds)

    monkeypatch.setattr(llm, "_pacer_for", lambda model: Pacer())
    # Stands in for the wait: the resting models are free again afterwards.
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: llm._resting_until.clear())
    return script, calls, pauses


def _generate(models=MODELS):
    return llm.generate("p", api_key="k", models=models, config={}, timeout_seconds=7)


def test_an_overloaded_model_hands_over_to_the_next(model):
    script, calls, _ = model
    script.update(primary=[_error(503, "This model is currently experiencing high demand.")], fallback=["answer"])
    assert _generate() == "answer"
    assert calls == [("primary", 7), ("fallback", 7)]


def test_an_overloaded_model_is_tried_last_for_a_while(model):
    """Without this, every file in an upload waited on the same overloaded model first."""
    script, calls, _ = model
    script.update(primary=[_error(503, "high demand")], fallback=["one", "two"])
    assert _generate() == "one"
    assert _generate() == "two"
    assert [name for name, _ in calls] == ["primary", "fallback", "fallback"]


def test_a_timeout_or_empty_answer_hands_over_to_the_next(model):
    script, calls, _ = model
    script.update(primary=[httpx.ReadTimeout("timed out"), ""], fallback=["", ""])
    with pytest.raises(llm.ModelUnavailable) as err:
        _generate()
    assert not err.value.rate_limited
    assert [name for name, _ in calls] == ["primary", "fallback", "fallback", "primary"]


def test_when_every_model_is_overloaded_the_list_is_tried_once_more(model):
    """Both models returned 503 at the same moment during a live test; a few seconds later they answered."""
    script, calls, _ = model
    busy = _error(503, "high demand")
    script.update(primary=[busy, busy], fallback=[busy, "answer"])
    assert _generate() == "answer"
    assert [name for name, _ in calls] == ["primary", "fallback", "primary", "fallback"]


def test_a_model_that_does_not_exist_is_not_retried(model):
    script, calls, _ = model
    script.update(primary=[_error(404, "not found")], fallback=[_error(404, "not found")])
    with pytest.raises(llm.ModelUnavailable):
        _generate()
    assert len(calls) == 2


def test_a_rate_limited_model_steps_aside_for_the_next(model):
    """Waiting a minute on one model while another is free made uploads crawl."""
    script, calls, pauses = model
    script.update(primary=[_error(429, "Quota exceeded. Please retry in 52.3s.")], fallback=["answer"])
    assert _generate() == "answer"
    assert [name for name, _ in calls] == ["primary", "fallback"]
    assert pauses == []


def test_when_every_model_is_briefly_limited_the_call_waits_for_the_first(model):
    """Two of three files in one upload used to fail with 'Retry after 52s'."""
    script, calls, pauses = model
    script.update(primary=[_error(429, "Please retry in 52.3s."), "answer"], fallback=[_error(429, "Please retry in 70s.")])
    assert _generate() == "answer"
    assert [name for name, _ in calls] == ["primary", "fallback", "primary"]
    assert pauses == [pytest.approx(52.3, abs=1)]


def test_waits_are_capped_per_call(model):
    script, calls, pauses = model
    limited = _error(429, "Quota exceeded. Please retry in 30s.")
    script.update(primary=[limited] * 5)
    with pytest.raises(llm.ModelUnavailable) as err:
        _generate(["primary"])
    assert err.value.rate_limited
    assert len(pauses) == llm.RATE_LIMIT_WAITS_PER_CALL
    assert len(calls) == llm.RATE_LIMIT_WAITS_PER_CALL + 1


def test_a_long_rate_limit_is_not_waited_and_is_reported(model):
    script, _, pauses = model
    script.update(primary=[_error(429, "Quota exceeded. Please retry in 3600s.")])
    with pytest.raises(llm.ModelUnavailable) as err:
        _generate(["primary"])
    assert pauses == []
    assert err.value.rate_limited and err.value.retry_after == "60m"


def test_a_missing_key_never_calls_the_model(model):
    _, calls, _ = model
    with pytest.raises(llm.ModelUnavailable):
        llm.generate("p", api_key=None, models=MODELS, config={}, timeout_seconds=7)
    assert calls == []


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("Please retry in 52.3s.", 52.3), ("retry in 900ms", 0.9), ('"retryDelay": "20s"', 20.0), ("no hint", None)],
)
def test_retry_after_seconds(text, seconds):
    assert llm.retry_after_seconds(text) == (pytest.approx(seconds) if seconds else None)


def test_chat_uses_its_own_deadline_and_maps_rate_limits(model):
    script, calls, _ = model
    limited = _error(429, "Quota exceeded. Please retry in 3600s.")
    script.update({name: [limited] for name in llm.CHAT_MODEL_CANDIDATES})
    with pytest.raises(chat.ChatUnavailable) as err:
        chat.ask_model("Why is my HbA1c high?", "k")
    assert err.value.rate_limited
    assert all(timeout == llm.CHAT_MODEL_TIMEOUT_SECONDS for _, timeout in calls)


def test_pacer_pause_holds_every_caller(monkeypatch):
    clock = [100.0]
    sleeps = []
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock[0])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(llm.time, "sleep", fake_sleep)
    pacer = llm._CallPacer(per_minute=10)
    pacer.pause(30)
    pacer.wait()
    assert sum(sleeps) == pytest.approx(30)


def test_a_model_whose_daily_quota_is_spent_is_skipped_until_it_resets(model):
    """Each free model has its own daily quota; asking a spent one again wastes a call per file."""
    script, calls, _ = model
    spent = _error(429, "Quota exceeded. Please retry in 79200s.")
    script.update(primary=[spent], fallback=["one", "two"])
    assert _generate() == "one"
    assert _generate() == "two"
    assert [name for name, _ in calls] == ["primary", "fallback", "fallback"]


def test_a_provider_without_a_key_is_left_out(model, monkeypatch):
    script, calls, _ = model
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    script.update({"groq:some-model": ["never"], "fallback": ["answer"]})
    assert _generate(["groq:some-model", "fallback"]) == "answer"
    assert [name for name, _ in calls] == ["fallback"]


def test_other_hosts_get_the_same_rate_limit_handling(model, monkeypatch):
    script, calls, pauses = model
    monkeypatch.setenv("GROQ_API_KEY", "g")
    script.update({"groq:some-model": [llm.ProviderError(429, "groq 429: slow down. Please retry in 7s."), "answer"]})
    assert _generate(["groq:some-model"]) == "answer"
    assert pauses == [pytest.approx(7, abs=1)]


def test_openai_compatible_request_shape(monkeypatch):
    """Extraction asks for JSON; the schema itself is in the prompt, since not every host accepts one."""
    sent = {}

    class Reply:
        status_code = 200
        headers: dict = {}

        def json(self):
            return {"choices": [{"message": {"content": " {\"ok\": 1} "}}]}

    def post(url, json, headers, timeout):
        sent.update(url=url, body=json, auth=headers["Authorization"], timeout=timeout)
        return Reply()

    monkeypatch.setenv("GROQ_API_KEY", "secret")
    monkeypatch.setattr(llm.httpx, "post", post)
    out = llm._call_model(None, "groq:llama-x", "prompt", {"temperature": 0.0, "response_mime_type": "application/json", "thinking_config": {}}, 30)
    assert out == '{"ok": 1}'
    assert sent["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert sent["body"] == {"model": "llama-x", "messages": [{"role": "user", "content": "prompt"}], "temperature": 0.0, "response_format": {"type": "json_object"}}
    assert sent["auth"] == "Bearer secret" and sent["timeout"] == 30

    llm._call_model(None, "groq:openai/gpt-oss-20b", "p", {"thinking_config": {"thinking_level": "low"}, "max_output_tokens": 2000}, 30)
    assert sent["body"]["reasoning_effort"] == "low", "left at medium, gpt-oss spent twice the tokens on the same answer"
    assert sent["body"]["max_completion_tokens"] == 2000


def test_a_few_seconds_limit_is_waited_on_the_same_fast_model(model):
    """Groq asked for 1s; moving on to an overloaded Gemini model cost two minutes instead."""
    script, calls, pauses = model
    script.update(primary=[_error(429, "Please retry in 1.2s."), "answer"], fallback=["slow answer"])
    assert _generate() == "answer"
    assert [name for name, _ in calls] == ["primary", "primary"]
    assert pauses == [pytest.approx(1.2)]


def test_a_model_without_room_this_minute_is_passed_over_without_asking(model):
    """Groq's free minute is 8,000 tokens: asking anyway was refused, and the answer then came from slow Gemini."""
    script, calls, _ = model
    script.update(primary=["never"], fallback=["answer"])
    llm._token_budget["primary"] = (8000, 100, llm.time.monotonic())
    assert llm.generate("x" * 5000, api_key="k", models=MODELS, config={}, timeout_seconds=7) == "answer"
    assert [name for name, _ in calls] == ["fallback"]


def test_the_budget_refills_over_the_minute(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(llm, "_token_budget", {"m": (6000, 0, 0.0)})
    assert llm._budget_wait("m", 3000) == pytest.approx(30)
    clock[0] = 30
    assert llm._budget_wait("m", 3000) == 0
    assert llm._budget_wait("m", 7000) is None, "more than the whole minute never fits"


def test_a_call_bigger_than_a_models_minute_skips_it(model):
    script, calls, _ = model
    script.update(primary=["never"], fallback=["answer"])
    llm._token_budget["primary"] = (1000, 1000, llm.time.monotonic())
    assert llm.generate("x" * 5000, api_key="k", models=MODELS, config={}, timeout_seconds=7) == "answer"
    assert [name for name, _ in calls] == ["fallback"]


def test_a_reply_records_the_hosts_budget(monkeypatch):
    class Reply:
        status_code = 200
        headers = {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "1234"}

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setenv("GROQ_API_KEY", "secret")
    monkeypatch.setattr(llm, "_token_budget", {})
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: Reply())
    llm._call_model(None, "groq:m", "p", {}, 30)
    assert llm._token_budget["groq:m"][:2] == (8000, 1234)


def test_each_host_is_paced_on_its_own():
    """Reading reports spent Gemini's 10 calls a minute, and Ask on Groq queued behind them."""
    assert llm._pacer_for("gemini-2.5-flash") is llm._model_call_pacer
    assert llm._pacer_for("groq:openai/gpt-oss-20b") is llm._pacer_for("groq:qwen/qwen3.8-27b")
    assert llm._pacer_for("groq:openai/gpt-oss-20b") is not llm._model_call_pacer


def test_gemini_is_not_given_the_answer_cap(monkeypatch):
    """Gemini counts its thinking against the cap, so a cap sized for Groq could cut its answer short."""
    seen = {}

    class Models:
        def generate_content(self, model, contents, config):
            seen["cap"] = config.max_output_tokens
            return type("R", (), {"text": "ok"})()

    monkeypatch.setattr(llm, "_client", lambda key: type("C", (), {"models": Models()})())
    assert llm._call_model("k", "gemini-3.5-flash", "p", {"max_output_tokens": 2000}, 30) == "ok"
    assert seen["cap"] is None


def test_ask_prefers_models_reading_reports_does_not_lean_on():
    assert llm.CHAT_MODEL_CANDIDATES[0] == "groq:openai/gpt-oss-20b"
    assert llm.EXTRACTION_MODEL_CANDIDATES[0] not in llm.CHAT_MODEL_CANDIDATES[:2]


def test_a_request_too_big_for_a_models_minute_does_not_bench_it(model):
    """Groq answers 413 when one question is bigger than its minute; smaller questions still fit right after."""
    script, calls, _ = model
    script.update(primary=[llm.ProviderError(413, "groq 413: Request too large"), "small answer"], fallback=["answer"])
    assert _generate() == "answer"
    assert _generate() == "small answer"


def _reply(status, headers, body):
    class Reply:
        status_code = status

        def json(self):
            return body

    Reply.headers = headers
    Reply.text = str(body)
    return Reply()


def test_openrouter_is_asked_not_to_think_for_a_low_effort_call(monkeypatch):
    """Free OpenRouter models ignored a low effort and spent the whole cap thinking, returning an empty answer."""
    sent = {}

    def post(url, json, headers, timeout):
        sent.update(json)
        return _reply(200, {}, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.httpx, "post", post)
    llm._call_model(None, "openrouter:baidu/ernie:free", "p", {"thinking_config": {"thinking_level": "low"}}, 30)
    assert sent["reasoning"] == {"enabled": False} and "reasoning_effort" not in sent


def test_openrouters_daily_reset_becomes_the_wait(monkeypatch):
    reset_ms = str(int((llm.time.time() + 3600) * 1000))
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: _reply(429, {"x-ratelimit-reset": reset_ms}, {"error": "free-models-per-day"}))
    with pytest.raises(llm.ProviderError) as err:
        llm._call_model(None, "openrouter:m:free", "p", {}, 30)
    assert llm.retry_after_seconds(str(err.value)) == pytest.approx(3600, abs=5)


def test_gemma_is_asked_without_a_thinking_setting(monkeypatch):
    """Gemma on the Gemini API refused Ask's config: 'Thinking level is not supported for this model'."""
    seen = {}

    class Models:
        def generate_content(self, model, contents, config):
            seen["thinking"] = config.thinking_config
            return type("R", (), {"text": "ok"})()

    monkeypatch.setattr(llm, "_client", lambda key: type("C", (), {"models": Models()})())
    assert llm._call_model("k", "gemma-4-26b-a4b-it", "p", {"thinking_config": {"thinking_level": "low"}}, 30) == "ok"
    assert seen["thinking"] is None
