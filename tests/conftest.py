import pytest

from hadapt.synthetic import generate


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "synthetic.tsv"
    classes = generate(path, seed=0)  # 3 benign + 1 attack activities, 20 graphs each
    return path, classes
