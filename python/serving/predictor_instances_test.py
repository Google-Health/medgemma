import ast
from pathlib import Path
from types import SimpleNamespace


def _load_predict():
    path = Path(__file__).resolve().parent / "predictor.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "predict":
                    fn_node = item
                    break
    assert fn_node is not None
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)

    class _ValidationError(Exception):
        pass

    ns = {
        "INSTANCES_KEY": "instances",
        "PREDICTIONS_KEY": "predictions",
        "Mapping": __import__("collections.abc").abc.Mapping,
        "Any": __import__("typing").Any,
        "model_runner": SimpleNamespace(ModelRunner=object),
        "jsonschema": SimpleNamespace(exceptions=SimpleNamespace(ValidationError=_ValidationError)),
        "cloud_logging_client": SimpleNamespace(warning=lambda *a, **k: None),
    }
    exec(compile(mod, str(path), "exec"), ns)  # noqa: S102
    return ns["predict"]


def test_predict_returns_list_for_single_instance_batch():
    predict = _load_predict()
    fake_self = SimpleNamespace(
        _instance_validator=None,
        _single_predict=lambda instance, model: {"id": "chatcmpl-1", "echo": instance},
    )

    out_single = predict(fake_self, {"instances": [{"prompt": "hi"}]}, object())
    assert isinstance(out_single["predictions"], list)
    assert out_single["predictions"] == [{"id": "chatcmpl-1", "echo": {"prompt": "hi"}}]

    out_multi = predict(fake_self, {"instances": [{"prompt": "a"}, {"prompt": "b"}]}, object())
    assert len(out_multi["predictions"]) == 2
