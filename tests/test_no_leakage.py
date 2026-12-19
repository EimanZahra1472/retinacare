"""Only scripts/evaluate_test.py may load the test split."""
import re


def test_only_evaluate_test_loads_test_split(repo_root):
    pattern = re.compile(r"allow_test\s*=\s*True|['\"]test['\"]\s*,\s*allow_test")
    offenders = []
    for path in list((repo_root / "src").rglob("*.py")) + list((repo_root / "scripts").rglob("*.py")) \
            + list((repo_root / "backend").rglob("*.py")):
        if path.name == "evaluate_test.py":
            continue
        if pattern.search(path.read_text(encoding="utf-8")):
            offenders.append(str(path))
    assert not offenders, f"test split loaded outside evaluate_test.py: {offenders}"


def test_training_code_never_names_test_split(repo_root):
    for rel in ("src/retinacare/training/trainer.py", "scripts/train.py", "scripts/evaluate_val.py",
                "src/retinacare/evaluation/report.py", "src/retinacare/evaluation/multilabel.py"):
        p = repo_root / rel
        if p.exists():
            text = p.read_text(encoding="utf-8")
            assert '"test"' not in text and "'test'" not in text, rel
