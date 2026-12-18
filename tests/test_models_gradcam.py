import numpy as np
import torch
from torchvision.models import densenet121

from retinacare.explain.gradcam import GradCAM
from retinacare.models import BaselineCNN, DenseNet121MultiLabel, build_model

K = 45


def test_output_shapes():
    x = torch.randn(2, 3, 224, 224)
    assert BaselineCNN(K)(x).shape == (2, K)
    assert DenseNet121MultiLabel(K, pretrained=False)(x).shape == (2, K)


def test_baseline_matches_proposal():
    m = BaselineCNN(K)
    convs = [mod for mod in m.modules() if isinstance(mod, torch.nn.Conv2d)]
    assert [c.out_channels for c in convs] == [32, 64, 128]
    assert all(c.kernel_size == (3, 3) for c in convs)
    assert not any(isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.Dropout)) for mod in m.modules())
    assert m.classifier.in_features == 128 and m.classifier.out_features == K


def test_densenet_wrapper_matches_torchvision_forward():
    torch.manual_seed(0)
    ours = DenseNet121MultiLabel(K, pretrained=False).eval()
    ref = densenet121(weights=None)
    ref.classifier = torch.nn.Linear(1024, K)
    ref.features.load_state_dict(ours.features.state_dict())
    ref.classifier.load_state_dict(ours.classifier.state_dict())
    ref.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(ours(x), ref(x), atol=1e-5)


def _cam(model, x, label):
    cam, logit = GradCAM(model)(x, label)
    return cam, logit


def test_gradcam_shape_range_and_logit_match():
    torch.manual_seed(0)
    model = DenseNet121MultiLabel(K, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    cam, logit = _cam(model, x, 3)
    assert cam.shape == (224, 224)
    assert cam.min() >= 0 and cam.max() <= 1
    with torch.no_grad():
        assert abs(model(x)[0, 3].item() - logit) < 1e-4
    # hooks are removed after the call
    assert len(model.final_relu._forward_hooks) == 0


def test_gradcam_baseline_and_zero_map():
    torch.manual_seed(0)
    model = BaselineCNN(K).eval()
    with torch.no_grad():
        model.classifier.weight.zero_()   # no feature increases the score -> all-zero map
    cam, _ = _cam(model, torch.randn(1, 3, 224, 224), 0)
    assert np.all(cam == 0) and np.isfinite(cam).all()


def test_gradcam_changes_when_weights_randomised():
    """Sanity check (Adebayo et al., 2018): a map that does not depend on the
    weights would be explaining the image, not the model."""
    torch.manual_seed(0)
    model = DenseNet121MultiLabel(K, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    cam1, _ = _cam(model, x, 0)
    torch.manual_seed(123)
    rand = build_model("densenet121", K).eval()
    cam2, _ = _cam(rand, x, 0)
    assert cam1.max() > 0 or cam2.max() > 0
    assert np.abs(cam1 - cam2).mean() > 0.01
