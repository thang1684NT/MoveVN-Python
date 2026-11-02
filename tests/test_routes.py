from collections import Counter

from fastapi.routing import APIRoute

from app.main import app


def _registered_routes() -> list[tuple[str, str]]:
    return [
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods - {"HEAD", "OPTIONS"}
    ]


def test_no_duplicate_method_and_path() -> None:
    duplicates = [key for key, count in Counter(_registered_routes()).items() if count > 1]
    assert not duplicates, f"Trùng route (handler khai báo sau bị bỏ qua): {duplicates}"


def test_national_id_routes_are_distinct() -> None:
    routes = set(_registered_routes())

    assert ("POST", "/verify/national-id") in routes
    assert ("POST", "/verify/national-id-file") in routes
    assert ("POST", "/verify/national-id/upload") in routes
