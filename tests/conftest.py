"""Shared fixtures: a tiny fake scikit-learn source tree, built into a real index
with the lightweight stand-in models, so every test runs offline in seconds."""
from __future__ import annotations

import json
import shutil
import textwrap
from pathlib import Path

import pytest

from app.checker import APIChecker
from app.config import Settings
from app.rag import NoBluff, build_nobluff
from tests.fakes import FakeLLM, HashingEmbedder, OverlapReranker

SPLIT_PY = '''
"""Splitting utilities."""


class KFold:
    """K-Fold cross-validator.

    Provides train/test indices to split data in train/test sets. Split
    dataset into k consecutive folds (without shuffling by default).

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds. Must be at least 2.

    shuffle : bool, default=False
        Whether to shuffle the data before splitting into batches.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of each fold when shuffle is True.

    Examples
    --------
    >>> from sklearn.model_selection import KFold
    >>> kf = KFold(n_splits=2)
    """

    def __init__(self, n_splits=5, *, shuffle=False, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y=None, groups=None):
        """Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        """
        n = len(X)
        for i in range(self.n_splits):
            yield i, n


def train_test_split(*arrays, test_size=None, train_size=None, random_state=None, shuffle=True, stratify=None):
    """Split arrays or matrices into random train and test subsets.

    Parameters
    ----------
    test_size : float or int, default=None
        If float, should be between 0.0 and 1.0. If train_size is also None,
        it will be set to 0.25.

    stratify : array-like, default=None
        If not None, data is split in a stratified fashion, using this as
        the class labels.
    """
    n_arrays = len(arrays)
    if n_arrays == 0:
        raise ValueError("At least one array required as input")
    return arrays


def _private_helper():
    return 1
'''

INIT_PY = '''
from ._split import KFold, train_test_split

__all__ = ["KFold", "train_test_split"]
'''

CV_RST = '''
.. _cross_validation:

===================================================
Cross-validation: evaluating estimator performance
===================================================

.. currentmodule:: sklearn.model_selection

Learning the parameters of a prediction function and testing it on the
same data is a methodological mistake. A random split into training and test
sets can be quickly computed with the :func:`train_test_split` helper function.

.. image:: ../images/grid_search_workflow.png
   :width: 400px

K-fold
------

:class:`KFold` divides all the samples in :math:`k` groups of samples,
called folds, of equal sizes (if possible). The prediction function is
learned using k - 1 folds, and the fold left out is used for test::

  >>> from sklearn.model_selection import KFold
  >>> kf = KFold(n_splits=2)

.. dropdown:: Implementation notes

  The folds are made by preserving the order of the samples unless shuffle
  is set, see :ref:`the glossary <glossary>`.

Stratified k-fold
-----------------

Stratification keeps the class proportions of the full data set in each
train and test fold, which matters for imbalanced classification problems
when using ``train_test_split`` with the stratify argument.
'''

ISSUES = [
    {"number": 101, "title": "KFold with shuffle=True gives different folds every run", "body":
     "<!-- template -->When I use `KFold(n_splits=3, shuffle=True)` the folds change on every run. Is this a bug?",
     "url": "https://github.com/scikit-learn/scikit-learn/issues/101", "created_at": "2023-01-02T00:00:00Z",
     "closed_at": "2023-01-05T00:00:00Z", "state_reason": "completed", "labels": ["Question"],
     "comments": [{"body": "Not a bug: set random_state to an integer to get the same folds every run.", "role": "MEMBER"},
                  {"body": "+1 same here", "role": "NONE"}]},
]


@pytest.fixture(scope="session")
def mini_src(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("sklearn_src")
    (root / "sklearn" / "model_selection" / "tests").mkdir(parents=True)
    (root / "sklearn" / "__init__.py").write_text('__all__ = ["model_selection"]\n')
    (root / "sklearn" / "model_selection" / "__init__.py").write_text(textwrap.dedent(INIT_PY))
    (root / "sklearn" / "model_selection" / "_split.py").write_text(textwrap.dedent(SPLIT_PY))
    (root / "sklearn" / "model_selection" / "tests" / "test_split.py").write_text("def test_x():\n    pass\n")
    (root / "doc" / "modules").mkdir(parents=True)
    (root / "doc" / "modules" / "cross_validation.rst").write_text(textwrap.dedent(CV_RST))
    return root


@pytest.fixture(scope="session")
def checker() -> APIChecker:
    return APIChecker()


@pytest.fixture
def settings(tmp_path, mini_src) -> Settings:
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    shutil.copytree(mini_src, data / "raw" / "scikit-learn")   # a copy, not a symlink: symlinks need admin rights on Windows
    (data / "raw" / "issues.jsonl").write_text("\n".join(json.dumps(i) for i in ISSUES) + "\n")
    return Settings(_env_file=None, data_dir=data, llm_api_key="", min_rerank_score=-1.0, min_similarity=0.15,
                    max_chunk_words=120, run_code=False)   # tests that run code turn it on explicitly


@pytest.fixture
def built(settings) -> Settings:
    from ingest.build_index import build
    build(settings, embedder=HashingEmbedder())
    return settings


def make_nobluff(s: Settings, checker: APIChecker, llm=None, **overrides) -> NoBluff:
    s = s.model_copy(update=overrides)
    return build_nobluff(s, embedder=HashingEmbedder(), reranker=OverlapReranker(),
                         llm=llm if llm is not None else FakeLLM(), checker=checker)


@pytest.fixture
def nobluff(built, checker) -> NoBluff:
    return make_nobluff(built, checker)
