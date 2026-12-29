"""An agent for tests: the official MCP client, talking to a real server process over standard input and output."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters


class ToolFailed(Exception):
    pass


class Agent:
    def __init__(self, portal, client):
        self._portal, self._client = portal, client

    def tools(self):
        return {t.name: t for t in self._portal.call(self._client.list_tools).tools}

    def raw(self, name, **args):
        return self._portal.call(lambda: self._client.call_tool(name, args, read_timeout_seconds=100))

    def call(self, name, **args):
        """The structured answer. `.text` of the raw answer is checked to say the same."""
        r = self.raw(name, **args)
        text = "\n".join(c.text for c in r.content)
        if r.is_error:
            raise ToolFailed(text)
        return SimpleNamespace(data=r.structured_content, text=text)

    def refused(self, name, **args):
        """The reason why a call was refused."""
        r = self.raw(name, **args)
        assert r.is_error, r.structured_content
        assert r.structured_content is None
        return r.content[0].text


@contextmanager
def agent(server):
    """`server`: a command with its environment, or a server object in this process."""
    with start_blocking_portal() as portal:
        with portal.wrap_async_context_manager(Client(server, read_timeout_seconds=100)) as client:
            yield Agent(portal, client)


def program(*args, env=None, module="stemsight"):
    return StdioServerParameters(command=sys.executable, args=["-m", module, *map(str, args)], env={k: str(v) for k, v in (env or {}).items()})


def as_json(text):
    return json.loads(text)
