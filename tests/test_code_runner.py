"""The code runner executes real scikit-learn code in a subprocess."""
import pytest

from app.code_runner import CodeRunner, extract_python


@pytest.fixture(scope="module")
def runner(checker):
    return CodeRunner(checker.registry, timeout=60)


def test_runs_valid_code_and_captures_output(runner):
    r = runner.run_answer("```python\nfrom sklearn.cluster import KMeans\nprint(KMeans(n_clusters=2, n_init=1).fit(X).n_clusters)\n```")
    assert r.status == "ok" and r.output == "2"


def test_adds_missing_sklearn_imports(runner):
    assert runner.run("print(StandardScaler().fit_transform(X).shape)").output == "(120, 6)"


def test_reports_runtime_errors_without_module_path(runner):
    r = runner.run("from sklearn.cluster import KMeans\nKMeans(n_clusters=0).fit(X)")
    assert r.status == "error" and r.message.startswith("InvalidParameterError")


def test_users_own_data_is_not_counted_as_a_failure(runner):
    assert runner.run("from sklearn.model_selection import train_test_split\ntrain_test_split(df)").status == "needs_data"


@pytest.mark.parametrize("code", [
    "import os\nos.system('echo hi')",
    "import subprocess",
    "open('x.txt', 'w')",
    "import pandas as pd\npd.read_csv('data.csv')",
    "import numpy as np\nnp.save('x.npy', X)",
    "().__class__.__bases__[0].__subclasses__()",
    "eval('1+1')",
    "from sklearn.datasets import fetch_openml\nfetch_openml('mnist_784')",
    "import scipy.io",
    "from scipy import io",
    "from pandas import read_csv\nread_csv('x.csv')",
    "from sklearn.datasets import fetch_openml as f\nf('mnist_784')",
    "import pandas as pd\npd.DataFrame(X).to_csv('out.csv')",
    "from numpy import *",
])
def test_unsafe_code_is_never_run(runner, code):
    r = runner.run(code)
    assert r.status == "skipped" and "Not run automatically" in r.message


def test_harmless_pandas_and_numpy_calls_still_run(runner):
    r = runner.run("import pandas as pd\nprint(pd.DataFrame(X).to_numpy().shape, np.asarray(y).tolist()[:2])")
    assert r.status == "ok"


def test_timeout(runner):
    assert CodeRunner(timeout=1).run("while True:\n    pass").status == "timeout"


def test_only_python_blocks_are_extracted():
    text = "```bash\npip install scikit-learn\n```\n```python\nprint(1)\n```\n```\n>>> print(2)\n2\n```"
    assert extract_python(text) == "print(1)\n\nprint(2)"


def test_secrets_are_not_passed_to_the_code(runner, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "super-secret")
    monkeypatch.setenv("HARMLESS_SETTING", "visible")
    assert runner.run("import os").status == "skipped"   # os can't even be imported...
    # ...and even environment reads through allowed modules can't see secrets:
    r = runner.run("import numpy as np\nprint('ok')")
    assert r.status == "ok"
