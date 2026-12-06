"""Retrieval plugin interface, shared by Python actions and the Bash CLI.

Configure a module:function implementing Backend, importable in the action's
Python environment (inside the image for Podman). No backend is bundled.
Functions receive the query, limit and environment.retrieval_kwargs, and yield
source/content dictionaries in relevance order. Use sources that help the task:
documentation, indexed knowledge, previous solutions, or a search service.
Plugins own querying/indexing and dependencies; imports and calls happen only
when search() runs, under the action's audit and network policy.
"""

import argparse
import json
import os
from collections.abc import Iterable
from importlib import import_module
from itertools import islice
from typing import Any, Protocol, TypedDict


class Result(TypedDict):
    source: str
    content: str


class Backend(Protocol):
    def __call__(self, query: str, *, limit: int, **kwargs: Any) -> Iterable[Result]: ...


def backend_parts(spec: str) -> tuple[str, str]:
    module, separator, name = spec.partition(":")
    if not separator or not module or not name or ":" in name:
        raise ValueError("Retrieval requires --retrieval-backend or environment.retrieval_backend as module:function")
    return module, name


def load_backend(spec: str) -> Backend:
    module, name = backend_parts(spec)
    backend = getattr(import_module(module), name)
    if not callable(backend):
        raise TypeError(f"Retrieval backend {spec!r} is not callable")
    return backend


def search(query: str, *, limit: int = 5, max_chars: int = 8000) -> str:
    """Query the configured backend; return bounded, source-labelled reference text."""
    if not query.strip() or limit < 1 or max_chars < 256:
        raise ValueError("query must not be blank, limit must be positive and max_chars must be at least 256")
    backend = load_backend(os.getenv("MINI_RETRIEVAL_BACKEND", ""))
    results = backend(query, limit=limit, **json.loads(os.getenv("MINI_RETRIEVAL_KWARGS", "{}")))
    output = ""
    for result in islice(results, limit):
        source, content = result["source"], result["content"]
        if not all(isinstance(value, str) and value.strip() for value in (source, content)):
            raise ValueError("Retrieval results require non-empty 'source' and 'content' strings")
        output += ("\n\n" if output else "") + f"Source: {json.dumps(source, ensure_ascii=False)}\n{content}"
        if len(output) > max_chars:
            marker = "\n[retrieval results truncated]"
            return output[: max_chars - len(marker)] + marker
    return output or "No retrieval results."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Query for the configured retrieval backend")
    parser.add_argument("--limit", type=int, default=5, help="Maximum results (default: %(default)s)")
    parser.add_argument("--max-chars", type=int, default=8000, help="Output character limit (default: %(default)s)")
    args = parser.parse_args()
    print(search(args.query, limit=args.limit, max_chars=args.max_chars))


if __name__ == "__main__":
    main()
