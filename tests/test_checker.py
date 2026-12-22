"""The checker runs against the real installed scikit-learn."""
import pytest


@pytest.mark.parametrize("code, kind, fragment", [
    ("import sklearn\nsklearn.auto_tune(X, y)", "missing", "sklearn.auto_tune"),
    ("from sklearn.ensemble import RandomForestClassifier\nRandomForestClassifier(learning_rate=0.1)", "bad_param", "learning_rate"),
    ("RandomForestClassifier(learning_rate=0.1)", "bad_param", "learning_rate"),       # no import, question style
    ("from sklearn.cross_validation import train_test_split", "wrong_import", "sklearn.model_selection"),
    ("from sklearn.metrics import f1score", "missing", "f1_score"),
    ("from sklearn.preprocessing import StandardScaler\ns = StandardScaler()\ns.fit_transfrom(X)", "missing_method", "fit_transform"),
    ("from sklearn.linear_model import LinearRegression\nm = LinearRegression()\nm.weights_", "missing_method", "weights_"),
    (">>> from sklearn.model_selection import KFold\n>>> KFold(n_splits=3, shufle=True)", "bad_param", "shuffle"),
])
def test_catches_made_up_apis(checker, code, kind, fragment):
    issues = checker.check_code(code)
    assert issues and issues[0].kind == kind
    assert fragment in issues[0].render()


@pytest.mark.parametrize("code", [
    "from sklearn.model_selection import train_test_split, GridSearchCV\nfrom sklearn.svm import SVC\n"
    "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y)\n"
    "gs = GridSearchCV(SVC(), {'C': [1, 10]}, cv=5, n_jobs=-1)\ngs.fit(X_tr, y_tr)\nprint(gs.best_params_)",
    "from sklearn.ensemble import RandomForestClassifier\nm = RandomForestClassifier().fit(X, y)\nm.feature_importances_",
    "def train_test_split(a):\n    return a\ntrain_test_split(1, anything=2)",   # the user's own function
    "import numpy as np\nnp.random.rand(3, foo=1)",                              # other libraries are ignored
    "this is not python at all (",
])
def test_quiet_on_valid_code(checker, code):
    assert checker.check_code(code) == []


def test_text_checks_code_blocks_inline_code_and_question_prose(checker):
    answer = "Use `KFold(n_splits=5, shuffle=True)` [1].\n```python\nfrom sklearn.model_selection import KFold\n```"
    assert checker.check_text(answer) == []
    q = "How do I use sklearn.auto_tune()? Is `train_test_splitt` right? What about KMeans(n_cluster=3)?"
    rendered = " ".join(i.render() for i in checker.check_text(q, is_question=True))
    assert "sklearn.auto_tune" in rendered and "train_test_split" in rendered and "n_clusters" in rendered


def test_answer_text_does_not_flag_parameter_names(checker):
    assert checker.check_text("Set `random_state` to an integer [1].") == []
