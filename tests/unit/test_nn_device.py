"""``NeuralNetworkUpdater(device=...)``: accepted values and how they resolve to a torch device."""

import pytest

torch = pytest.importorskip("torch")

from surrDAMH.surrogates.torch_perceptron_minibatches import NeuralNetworkUpdater, resolve_device

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("available, requested, expected", [
    (False, "cpu", "cpu"), (True, "cpu", "cpu"),
    (False, "auto", "cpu"), (True, "auto", "cuda"),
    (True, "cuda", "cuda"), (True, "gpu", "cuda"), (True, "GPU", "cuda"), (True, "cuda:1", "cuda:1"),
])
def test_resolve_device(monkeypatch, available, requested, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    assert resolve_device(requested) == expected


@pytest.mark.parametrize("requested", ["cuda", "gpu", "cuda:0"])
def test_gpu_requested_without_gpu_raises(monkeypatch, requested):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="needs a GPU"):
        resolve_device(requested)


@pytest.mark.parametrize("requested", ["gpus", "cuda:x", "", None, 0])
def test_invalid_device_raises(requested):
    with pytest.raises(ValueError, match="device must be"):
        resolve_device(requested)


def test_checkpoint_records_the_requested_device(monkeypatch):
    """A saved network re-resolves ``"auto"`` on the machine that loads it."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    updater = NeuralNetworkUpdater(no_parameters=2, no_observations=1, hidden_layer_sizes=(4,), device="auto",
                                   output_normalization="identity")
    assert updater.device == "cpu"
    assert updater._checkpoint_hparams()["device"] == "auto"
