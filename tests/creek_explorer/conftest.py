import pytest

from strawberrywatch.creek_explorer import create_app
from tests.creek_explorer import fixture


@pytest.fixture(scope="session")
def sample_app(tmp_path_factory):
    """Creek Explorer on the sample store, shared by the tests since it takes a few seconds to build."""
    store = fixture.build(tmp_path_factory.mktemp("explorer"))
    return create_app(store=store, inventory=fixture.inventory(), clock=fixture.clock)


@pytest.fixture(scope="session")
def sample_pages(sample_app):
    return sample_app.extensions["creek_explorer"]["pages"]


@pytest.fixture(scope="session")
def rendered(sample_app):
    """{route: HTML} for the three pages."""
    client = sample_app.test_client()
    return {
        route: client.get(route).get_data(as_text=True)
        for route in ("/", "/water-chemistry/", "/about/")
    }
