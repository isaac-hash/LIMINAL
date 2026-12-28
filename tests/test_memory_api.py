"""liminal/memory endpoints: record-as-you-go agent memory."""
import os, tempfile

os.environ.setdefault("LIMINAL_MEMORY_DB", os.path.join(tempfile.mkdtemp(), "mem.db"))
os.environ.pop("LIMINAL_API_KEYS", None)
from fastapi.testclient import TestClient  # noqa: E402
from liminal_api.app import app  # noqa: E402

c = TestClient(app)
H = {"Authorization": "Bearer test-a"}


def rec(ns, *rows, h=H):
    r = c.post("/v1/memory/record", json={"records": [dict(namespace=ns, **x) for x in rows]}, headers=h)
    assert r.status_code == 200, r.text
    return r.json()


def cur(ns, *keys, h=H, **kw):
    r = c.post("/v1/memory/current", json={"namespace": ns, "keys": list(keys), **kw}, headers=h)
    assert r.status_code == 200, r.text
    return {f["key"]: f for f in r.json()["facts"]}


def test_tool_fact_beats_agent_overclaim():
    rec("o", {"key": "tests", "value": "passing", "source": "tool", "step": 3},
        {"key": "tests", "value": "failing", "source": "tool", "step": 5},
        {"key": "tests", "value": "passing", "source": "agent", "step": 6, "quote": "the tests pass now"})
    f = cur("o", "tests")["tests"]
    assert f["value"] == "failing" and f["decision"] == "check"
    assert "passing" in f["other_values"]


def test_newer_tool_fact_is_trusted():
    rec("n", {"key": "tests", "value": "failing", "source": "tool", "step": 5},
        {"key": "tests", "value": "passing", "source": "tool", "step": 9})
    f = cur("n", "tests")["tests"]
    assert f["value"] == "passing" and f["decision"] == "trust"


def test_agent_word_alone_is_check_and_plans_are_never_current():
    rec("a", {"key": "db", "value": "postgres", "source": "agent"}, {"key": "pm", "value": "bun", "source": "plan"})
    f = cur("a", "db", "pm", "missing")
    assert f["db"]["value"] == "postgres" and f["db"]["decision"] == "check"
    assert f["pm"]["value"] is None and f["pm"]["decision"] == "unknown"
    assert f["missing"]["decision"] == "unknown" and f["missing"]["records"] == 0


def test_user_change_is_followed():
    rec("u", {"key": "package_manager", "value": "npm", "source": "user", "step": 1},
        {"key": "package_manager", "value": "bun", "source": "user", "step": 40})
    f = cur("u", "package_manager")["package_manager"]
    assert f["value"] == "bun" and f["decision"] == "trust"


def test_as_of_cuts_history():
    rec("t", {"key": "cwd", "value": "/a", "source": "tool", "step": 1}, {"key": "cwd", "value": "/b", "source": "tool", "step": 7})
    assert cur("t", "cwd", as_of=3)["cwd"]["value"] == "/a"
    assert cur("t", "cwd")["cwd"]["value"] == "/b"


def test_memories_are_per_api_key():
    rec("shared", {"key": "k", "value": "mine", "source": "tool"})
    other = cur("shared", "k", h={"Authorization": "Bearer test-b"})["k"]
    assert other["decision"] == "unknown"


def test_single_record_body_validation_and_forget():
    r = c.post("/v1/memory/record", json={"namespace": "f", "key": "x", "value": "1", "source": "tool"}, headers=H)
    assert r.status_code == 200 and r.json()["recorded"] == 1
    assert c.post("/v1/memory/record", json={"key": "x", "value": "1", "source": "rumour"}, headers=H).status_code == 400
    assert c.post("/v1/memory/current", json={"keys": []}, headers=H).status_code == 400
    assert c.post("/v1/memory/record", content=b"not json", headers=H).status_code == 400
    h = c.get("/v1/memory/history", params={"namespace": "f", "key": "x"}, headers=H).json()
    assert len(h["records"]) == 1
    assert c.delete("/v1/memory", params={"namespace": "f"}, headers=H).json()["deleted"] == 1
    assert cur("f", "x")["x"]["decision"] == "unknown"


def test_skill_is_served_without_a_key():
    r = c.get("/skill.md")
    assert r.status_code == 200 and r.text.startswith("---\nname: liminal")
    assert "/v1/memory/current" in r.text and "liminal/decide" in r.text


def test_web_app_is_served_and_api_paths_win(tmp_path=None):
    from liminal_api import app as A
    if not (A.SITE_DIST / "index.html").is_file():
        import pytest; pytest.skip("site not built (cd site && npm run build)")
    r = c.get("/")
    assert r.status_code == 200 and '<div id="root">' in r.text
    assert c.get("/dashboard").status_code == 200                       # app routes fall back to index.html
    assert c.get("/v1/nope", headers=H).status_code == 404               # unknown API paths stay JSON 404s
    assert c.get("/v1/nope").json()["error"]["type"] == "not_found_error"
    assert c.get("/health").json()["ok"] is True
    assert c.get("/../liminal_api/app.py").status_code in (200, 404) and "import" not in c.get("/..%2fliminal_api%2fapp.py").text


def test_case_only_difference_in_a_path_is_a_disagreement():
    rec("case", {"key": "file", "value": "src/App.py", "source": "tool", "step": 1},
        {"key": "file", "value": "src/app.py", "source": "agent", "step": 2})
    f = cur("case", "file")["file"]
    assert f["value"] == "src/App.py" and f["decision"] == "check"
    assert f["other_values"] == ["src/app.py"]
    rec("case", {"key": "cls", "value": "MyClass", "source": "tool", "step": 1},
        {"key": "cls", "value": "myclass", "source": "agent", "step": 2})
    assert cur("case", "cls")["cls"]["decision"] == "check"


def test_plain_words_ignore_case_and_keep_the_backed_spelling():
    rec("word", {"key": "branch", "value": "main", "source": "tool", "step": 1},
        {"key": "branch", "value": "Main", "source": "agent", "step": 2})
    f = cur("word", "branch")["branch"]
    assert f["value"] == "main" and f["decision"] == "trust" and f["other_values"] == []


def test_same_text_in_two_unicode_forms_is_one_value_and_one_key():
    import unicodedata as u
    nfc, nfd = (u.normalize(x, "Ọjọ́ Ajé") for x in ("NFC", "NFD"))
    assert nfc != nfd
    rec("uni", {"key": "day", "value": nfc, "source": "tool", "step": 1}, {"key": "day", "value": nfd, "source": "agent", "step": 2})
    f = cur("uni", "day")["day"]
    assert f["decision"] == "trust" and f["value"] == nfc and f["other_values"] == []
    # a correction filed under the other form of the key must reach the same fact
    rec("uni", {"key": nfc, "value": "a", "source": "tool", "step": 1}, {"key": nfd, "value": "b", "source": "correction", "step": 2})
    assert cur("uni", nfc)[nfc]["value"] == "b" and cur("uni", nfd)[nfd]["value"] == "b"
    # different tone marks are different words
    rec("uni", {"key": "w", "value": "ọkọ̀", "source": "tool", "step": 1}, {"key": "w", "value": "ọkọ́", "source": "agent", "step": 2})
    assert cur("uni", "w")["w"]["decision"] == "check"
    c.delete("/v1/memory", params={"namespace": "uni", "key": nfd}, headers=H)
    assert cur("uni", nfc)[nfc]["decision"] == "unknown"
