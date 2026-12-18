"""The app's routes as FastAPI serves them: the full list and the route a request matched.

Since FastAPI 0.137 `include_router` no longer copies the routes of the included
router into its parent; it adds one node for the router, so `app.routes` is a
tree and holds few real endpoints. The route a request matched,
`scope["route"]`, is the route object as declared on its own router: without
the prefixes, tags and dependencies added by the `include_router` calls above it
(`/projects/{project_id}`, not `/api/v1/projects/{project_id}`).

Code that needs a route's effective path, tags or dependencies reads them here,
through FastAPI's public `iter_route_contexts`, never from `app.routes` or
`scope["route"]` directly:

- `api_routes(app)`: every path operation (route checks, coverage tools).
- `matched_route(scope)`: the route a request matched (metric labels, RBAC, API tokens).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

from fastapi.routing import APIRoute, RouteContext, iter_route_contexts
from starlette.applications import Starlette
from starlette.routing import Match, Mount
from starlette.types import Scope


def api_routes(app: Starlette) -> list[RouteContext]:
    """Every path operation of the app with its effective path, tags and dependencies.

    A router included under several prefixes gives one entry per prefix.
    """
    contexts = iter_route_contexts(app.routes)
    return [context for context in contexts if isinstance(context.route, APIRoute)]


@dataclass
class _Index:
    # id(declared route) -> its effective routes (one per prefix it is included under).
    by_route: dict[int, list[RouteContext]] = field(default_factory=dict)
    # (mounted app, its route): a mount is found by its app, see `matched_route`.
    mounts: list[tuple[object, RouteContext]] = field(default_factory=list)


# Built per app on first use; weak keys, because the tests build many apps.
_INDEXES: WeakKeyDictionary[Starlette, _Index] = WeakKeyDictionary()


def _index(app: Starlette, *, rebuild: bool = False) -> _Index:
    index = None if rebuild else _INDEXES.get(app)
    if index is None:
        index = _Index()
        for context in iter_route_contexts(app.routes):
            index.by_route.setdefault(id(context.route), []).append(context)
            if isinstance(context.route, Mount):
                index.mounts.append((context.route.app, context))
        _INDEXES[app] = index
    return index


def matched_route(scope: Scope) -> RouteContext | None:
    """The effective route the request matched; None if it matched none (404).

    Valid once routing is done: in a dependency, or in a middleware after the
    response. Routes are registered at startup; a route added or included after
    the first request is found by building the index again.
    """
    app = scope.get("app")
    route = scope.get("route")
    if route is None:
        # FastAPI sets no `route` for a mount (static files); the mount leaves its
        # app in `endpoint`. A request that matched nothing has neither.
        endpoint = scope.get("endpoint")
        if endpoint is None or not isinstance(app, Starlette):
            return None
        return next((mount for app_, mount in _index(app).mounts if app_ is endpoint), None)
    if isinstance(app, Starlette):
        for rebuild in (False, True):
            # A route included under several prefixes has one context per prefix:
            # the one whose path matches this request is the right one. PARTIAL is a
            # match with another method (405); it has a route template too.
            for context in _index(app, rebuild=rebuild).by_route.get(id(route), ()):
                if context.matches(scope)[0] is not Match.NONE:
                    return context
    # Not in the app's route tree (a route probed directly in a test): as declared.
    return RouteContext(route)
