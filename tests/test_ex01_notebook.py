import json
import math
import glob
import pytest
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

TOTAL_TESTS = 4
# -------------------------------------------------
# Helpers
# -------------------------------------------------

def find_notebook():
    notebooks = glob.glob("exercises/*.ipynb")
    if not notebooks:
        pytest.fail("No notebook found in root folder")
    return notebooks[0]


def execute_notebook(path):
    with open(path) as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=120, kernel_name="python3")

    try:
        ep.preprocess(nb, {"metadata": {"path": "."}})
    except Exception as e:
        pytest.fail(f"Notebook execution failed:\n{e}")

    return nb


def extract_json(nb):
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue

        for out in cell.get("outputs", []):
            if out["output_type"] == "stream":

                text = out.get("text", "").strip()

                # Try each line (in case there are multiple prints)
                for line in text.splitlines():
                    line = line.strip()

                    if line.startswith("{") and line.endswith("}"):
                        try:
                            return json.loads(line)
                        except json.JSONDecodeError:
                            continue

    pytest.fail(
        "No JSON output found.\n"
        "Make sure you print a JSON dictionary at the end of the notebook."
    )

def pytest_terminal_summary(terminalreporter):
    passed = len(terminalreporter.stats.get('passed', []))
    total = TOTAL_TESTS

    terminalreporter.write_sep(
        "=",
        f"FINAL SCORE: {passed}/{total} ({100*passed/total:.0f}%)"
    )
    
@pytest.fixture(scope="module")
def results():
    path = find_notebook()
    nb = execute_notebook(path)
    return extract_json(nb)


# -------------------------------------------------
# Tests
# -------------------------------------------------

def test_I_value(results):
    expected_I = results["b"] * (results["h"] ** 3) / 12
    assert math.isclose(results["I"], expected_I, rel_tol=1e-6)


def test_k_value(results):
    expected_k = 3 * results["E"] * results["I"] / (results["L"] ** 3)
    assert math.isclose(results["k"], expected_k, rel_tol=1e-6)


def test_descricao_string(results):
    assert isinstance(results["descricao"], str)


def test_rigidez_alta(results):
    assert results["rigidez_alta"] == (results["k"] > 10000)