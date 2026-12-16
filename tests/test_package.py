import whetstone


def test_package_exposes_version() -> None:
    assert isinstance(whetstone.__version__, str)
    assert whetstone.__version__.count(".") == 2
