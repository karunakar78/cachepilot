import cachepilot


def test_package_has_version():
    from importlib.metadata import version

    assert cachepilot.__version__ == version("cachepilot")
    assert len(cachepilot.__version__.split(".")) == 3
