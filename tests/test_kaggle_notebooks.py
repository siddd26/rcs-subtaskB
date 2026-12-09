import ast
import json

import pytest

from scripts.make_kaggle_notebooks import NOTEBOOK_DIR, SCRIPT_PATH, VARIANTS, build_notebook


def _cells(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_notebook_embeds_the_training_script_unchanged(name):
    script = SCRIPT_PATH.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
    cells = _cells(NOTEBOOK_DIR / f"{name}.ipynb")

    assert cells[-1] == script


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_committed_notebook_matches_the_generator(name):
    model, use_context, description = VARIANTS[name]
    script = SCRIPT_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    expected = build_notebook(name, model, use_context, description, script)
    committed = json.loads((NOTEBOOK_DIR / f"{name}.ipynb").read_text(encoding="utf-8"))

    assert committed == expected


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_notebook_cells_are_valid_python_and_set_the_input(name):
    cells = _cells(NOTEBOOK_DIR / f"{name}.ipynb")
    for cell in cells:
        ast.parse(cell)

    model, use_context, _ = VARIANTS[name]
    settings = cells[1]
    assert f"USE_CONTEXT = {use_context}" in settings
    assert f'SELECTED_MODEL = "{model}"' in settings


def test_every_notebook_model_is_configured_in_the_script():
    script = SCRIPT_PATH.read_text(encoding="utf-8")
    for model, _, _ in VARIANTS.values():
        assert f'("{model}",' in script
