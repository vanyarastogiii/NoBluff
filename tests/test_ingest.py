from app.schema import read_chunks
from ingest.code_parser import CodeParser, signature_of, split_docstring, split_items
from ingest.docs_parser import DocsParser, clean_rst, make_id
from ingest.fixed_chunks import windows
from ingest.issues import issue_to_chunks
from ingest.symbols import PublicAPI, find_symbols, split_by_words
from tests.conftest import ISSUES


def test_public_api_maps_private_module_to_public_path(mini_src):
    api = PublicAPI.from_source(mini_src)
    assert api.public_path("sklearn.model_selection._split", "KFold") == "sklearn.model_selection.KFold"
    assert api.public_path("sklearn.model_selection._split", "_private_helper") is None


def test_docstring_sections_and_items():
    doc = "Summary line.\n\nParameters\n----------\na : int, default=1\n    The a.\nb : str\n    The b.\n\nReturns\n-------\nx : int\n"
    sections = dict(split_docstring(doc))
    assert set(sections) == {"Description", "Parameters", "Returns"}
    assert split_items(sections["Parameters"])[0].startswith("a : int, default=1")


def test_code_chunks_keep_parameters_with_explanations_and_link_to_github(mini_src):
    api = PublicAPI.from_source(mini_src)
    chunks = CodeParser(mini_src, api, "1.10.0", "https://scikit-learn.org/1.10", "scikit-learn/scikit-learn",
                        max_words=60).parse()
    titles = [c.title for c in chunks]
    assert any(t.startswith("KFold · Parameters") for t in titles)
    assert "KFold.split · Parameters" in titles
    assert "train_test_split · source code" in titles
    assert not any("_private_helper" in t for t in titles)
    assert not any("tests/" in c.path for c in chunks)
    params = next(c for c in chunks if c.title.startswith("KFold · Parameters"))
    assert "n_splits : int, default=5" in params.text and "(n_splits=5, *, shuffle=False" in params.text
    assert params.url.endswith("generated/sklearn.model_selection.KFold.html")
    assert params.meta["github_url"].startswith("https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/")
    assert "KFold" in params.symbols


def test_signature_shows_defaults_without_self():
    import ast
    cls = ast.parse("class A:\n    def __init__(self, n=5, *, flag=False):\n        pass").body[0]
    assert signature_of(cls) == "(n=5, *, flag=False)"


def test_rst_cleaning_and_sections(mini_src):
    dp = DocsParser(mini_src, {"KFold", "train_test_split"}, "https://scikit-learn.org/1.10")
    chunks = dp.parse()
    kfold = next(c for c in chunks if c.title.endswith("K-fold"))
    assert kfold.url == "https://scikit-learn.org/1.10/modules/cross_validation.html#k-fold"
    assert ":class:" not in kfold.text and "KFold divides" in kfold.text
    assert "Implementation notes" in kfold.text           # dropdown content kept
    assert ".. image" not in " ".join(c.text for c in chunks)
    assert "KFold" in kfold.symbols
    assert make_id("Stratified k-fold") == "stratified-k-fold"
    assert clean_rst([":ref:`grid search <grid_search>` and ``code``"]) == "grid search and `code`"


def test_symbols_in_prose_need_to_be_distinctive():
    names = {"shuffle", "train_test_split", "KFold"}
    assert find_symbols("we shuffle the data with train_test_split", names) == ["train_test_split"]
    assert set(find_symbols("use `shuffle` or KFold", names)) == {"shuffle", "KFold"}


def test_split_by_words_packs_paragraphs():
    assert split_by_words(["a b c", "d e", "f g h i"], 5) == ["a b c\n\nd e", "f g h i"]


def test_issue_chunks_keep_maintainer_replies_only():
    chunks = issue_to_chunks(ISSUES[0], {"KFold"})
    text = chunks[0].text
    assert "set random_state" in text and "+1 same here" not in text and "template" not in text
    assert chunks[0].symbols == ["KFold"] and chunks[0].url.endswith("/issues/101")


def test_fixed_windows_overlap():
    w = windows(" ".join(str(i) for i in range(100)), size=40, overlap=10)
    assert len(w) == 3 and w[1].split()[0] == "30"


def test_build_index_writes_chunks_bm25_and_vectors(built):
    chunks = read_chunks(built.chunks_file())
    kinds = {c.source_type for c in chunks}
    assert kinds == {"code", "docs", "issue"}
    assert built.bm25_dir().exists() and (built.index_dir / "api_names.json").exists()
    from app.vector_store import VectorStore
    assert VectorStore(built.chroma_dir, built.collection_name()).count() == len(chunks)


def test_fixed_chunking_index(settings):
    from ingest.build_index import build
    s = settings.model_copy(update={"chunking": "fixed"})
    counts = build(s, skip_embeddings=True)
    assert counts and s.chunks_file().name == "chunks_fixed.jsonl"
