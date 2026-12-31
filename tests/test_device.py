import pytest

from ketab_ocr import _onnx, cli


def test_device_defaults_to_cpu(monkeypatch):
    monkeypatch.delenv("KETAB_DEVICE", raising=False)
    assert _onnx.resolve_device() == "cpu"


def test_environment_sets_the_default_and_the_argument_wins(monkeypatch):
    monkeypatch.setenv("KETAB_DEVICE", "GPU")
    assert _onnx.resolve_device() == "gpu"
    assert _onnx.resolve_device("cpu") == "cpu"


def test_unknown_device_is_refused(monkeypatch):
    monkeypatch.delenv("KETAB_DEVICE", raising=False)
    with pytest.raises(ValueError, match="cpu, gpu"):
        _onnx.resolve_device("xpu")


def test_cli_passes_device_and_threads(monkeypatch):
    seen = {}

    class Reader:
        @classmethod
        def from_hub(cls, version, revision=None, **options):
            seen.update(options)
            return cls()

        def read_many(self, inputs, crop=True, mark_raised=False):
            return ["" for _ in inputs]

    monkeypatch.setattr(cli, "KetabOCR", Reader)
    assert cli.main(["line.png", "--device", "gpu", "--threads", "1"]) == 0
    assert seen == {"spelling": False, "device": "gpu", "threads": 1}


def test_cli_refuses_unknown_device():
    with pytest.raises(SystemExit):
        cli.main(["line.png", "--device", "xpu"])


def _spin_entry(monkeypatch, value):
    seen = {}

    class Options:
        def add_session_config_entry(self, key, val):
            seen[key] = val

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    if value is None:
        monkeypatch.delenv("KETAB_SPIN", raising=False)
    else:
        monkeypatch.setenv("KETAB_SPIN", value)
    monkeypatch.setattr(_onnx.ort, "SessionOptions", Options)
    monkeypatch.setattr(_onnx.ort, "InferenceSession", stop)
    with pytest.raises(Stop):
        _onnx.session("model.onnx", device="cpu")
    return seen


def test_threads_do_not_spin_by_default(monkeypatch):
    seen = _spin_entry(monkeypatch, None)
    assert seen == {"session.intra_op.allow_spinning": "0", "session.inter_op.allow_spinning": "0"}


def test_ketab_spin_brings_back_spinning(monkeypatch):
    seen = _spin_entry(monkeypatch, "1")
    assert seen == {"session.intra_op.allow_spinning": "1", "session.inter_op.allow_spinning": "1"}
