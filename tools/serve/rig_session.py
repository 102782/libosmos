#!/usr/bin/env python3
"""rig_session.py - convert a rig sqlite session into a sanitized session_bench.py fixture.

    python3 tools/serve/rig_session.py --db SESSIONS.sqlite --session ID_PREFIX --request CAPTURED.json \\
        --out FIXTURE.json [--name <username> --name <handle> ...] [--home /home/user]
"""
import argparse
import json
import re
import sqlite3
import sys

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SCOPES = re.compile(r"(Token scopes:)[^\n]*")
TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,})\b")


class Sanitizer:
    def __init__(self, names, home):
        self.names = sorted({n for n in names if n}, key=len, reverse=True)
        self.home = home.rstrip("/") if home else None
        self.count = {"email": 0, "token": 0, "scopes": 0, "home": 0, "name": 0}

    def __call__(self, s):
        if not isinstance(s, str):
            return s
        s, n = EMAIL.subn("user@example.com", s)
        self.count["email"] += n
        s, n = TOKEN.subn("<token>", s)
        self.count["token"] += n
        s, n = SCOPES.subn(r"\1 <scopes>", s)
        self.count["scopes"] += n
        if self.home:
            n = s.count(self.home)
            s = s.replace(self.home, "/home/user")
            self.count["home"] += n
        for name in self.names:
            s, n = re.subn(re.escape(name), "user", s)
            self.count["name"] += n
        return s

    def walk(self, x):
        if isinstance(x, dict):
            return {k: self.walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [self.walk(v) for v in x]
        return self(x)


def session_id(db, prefix):
    escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    ids = [r[0] for r in db.execute("select id from sessions where id like ? escape '\\'", (escaped + "%",))]
    if len(ids) != 1:
        sys.exit(f"rig_session: {len(ids)} sessions start {prefix!r} (one wanted)")
    return ids[0]


def messages_of(db, sid):
    calls = {}
    for seq, cid, name, args, result, err in db.execute(
            "select message_seq, id, name, args, result, err from tool_calls "
            "where session_id = ? order by started_at, rowid", (sid,)):
        calls.setdefault(seq, []).append((cid, name, args, result if err is None else f"error: {err}"))
    out, steps = [], []
    for seq, role, content, reasoning in db.execute(
            "select seq, role, content, reasoning from messages where session_id = ? order by seq, rowid", (sid,)):
        if role == "user":
            out.append({"role": "user", "content": content or ""})
            continue
        if role != "assistant":
            sys.exit(f"rig_session: message {seq}: a role {role!r} not read")
        m = {"role": "assistant", "content": content or ""}
        if reasoning:
            m["reasoning_content"] = reasoning
        mine = calls.get(seq, [])
        if mine:
            m["tool_calls"] = [{"id": c, "type": "function", "function": {"name": n, "arguments": a or "{}"}}
                               for c, n, a, _ in mine]
        steps.append(len(out))
        out.append(m)
        out.extend({"role": "tool", "tool_call_id": c, "content": r or ""} for c, _, _, r in mine)
    return out, steps


def main():
    ap = argparse.ArgumentParser(description="Convert a rig sqlite session into a sanitized session_bench.py fixture.")
    ap.add_argument("--db", required=True)
    ap.add_argument("--session", required=True, help="the session id, or a prefix of it")
    ap.add_argument("--request", required=True, help="a request rig sent (its system prompt and tools)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", action="append", default=[], help="a name to replace (repeatable)")
    ap.add_argument("--home", help="the home directory to replace (default: none)")
    a = ap.parse_args()

    db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    try:
        sid = session_id(db, a.session)
        model, started, version = db.execute("select model, started_at, version from sessions where id = ?", (sid,)).fetchone()
        convo, steps = messages_of(db, sid)
    finally:
        db.close()

    with open(a.request, encoding="utf-8") as f:
        req = json.load(f)
    system = [m for m in req["messages"] if m["role"] == "system"]
    if len(system) != 1:
        sys.exit("rig_session: the captured request has no single system message")
    clean = Sanitizer(a.name, a.home)
    fixture = clean.walk({
        "source": {"harness": f"rig {version}", "model": model, "started": started[:10],
                   "preamble": "the captured request's: its system prompt and tools"},
        "request": {k: req[k] for k in ("reasoning_effort", "chat_template_kwargs") if k in req},
        "tools": req.get("tools", []),
        "messages": system + convo,
        "steps": [s + 1 for s in steps],
    })
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(fixture, f, indent=1)
    users = sum(1 for m in fixture["messages"] if m["role"] == "user")
    tools = sum(1 for m in fixture["messages"] if m["role"] == "tool")
    print(f"{a.out}: {len(fixture['messages'])} messages ({users} user, {len(steps)} assistant steps, {tools} tool "
          f"results), {len(fixture['tools'])} tools; replaced: " + ", ".join(f"{k} {v}" for k, v in clean.count.items()))


if __name__ == "__main__":
    sys.exit(main())
