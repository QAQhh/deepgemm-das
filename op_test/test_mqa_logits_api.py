"""Exercise the Python calling contract without loading a GPU extension."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def api(monkeypatch):
    calls = []
    sentinel = object()

    def record(kind):
        def invoke(*args):
            calls.append((kind, args))
            return sentinel
        return invoke

    package = ModuleType('_mqa_wrapper_test')
    package.__path__ = []
    package.op = SimpleNamespace(mqa_logits=record('dense'), mqa_logits_compact=record('compact'))
    monkeypatch.setitem(sys.modules, package.__name__, package)
    # The wrapper only needs torch.Tensor for annotations; test routing independently.
    torch_stub = ModuleType('torch')
    torch_stub.Tensor = object
    monkeypatch.setitem(sys.modules, 'torch', torch_stub)
    spec = importlib.util.spec_from_file_location(package.__name__ + '.mqa_logits', ROOT / 'deepgemm/mqa_logits.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.mqa_logits, calls, sentinel


def arguments(m=17, n=513, h=8, d=128):
    return (SimpleNamespace(shape=(m, h, d)), SimpleNamespace(shape=(n, d)),
            object(), object(), object())


@pytest.mark.parametrize('clean', [False, True])
@pytest.mark.parametrize('with_out', [False, True])
def test_dense_forwards_tensor_identity_and_optional_arguments(api, clean, with_out):
    call, recorded, result = api
    args = arguments()
    scale, output = object(), object() if with_out else None
    assert call(*args, scale, clean, output) is result
    assert recorded == [('dense', args + (17, 513, 8, 128, scale, clean, output))]


def test_dense_defaults(api):
    call, recorded, result = api
    args = arguments()
    assert call(*args) is result
    assert recorded == [('dense', args + (17, 513, 8, 128, None, True, None))]


@pytest.mark.parametrize('width', [1, 257, 2**31 - 1])
@pytest.mark.parametrize('clean', [False, True])
def test_compact_routes_width_and_ignores_clean(api, width, clean):
    call, recorded, result = api
    args, scale = arguments(), object()
    assert call(*args, kv_scale=scale, clean_logit=clean, max_seqlen_k=width) is result
    assert recorded == [('compact', args + (17, 513, 8, 128, scale, width))]


@pytest.mark.parametrize('width', [True, False, 1.5, '64', object()])
def test_rejects_noninteger_capacity_before_native_call(api, width):
    call, recorded, _ = api
    with pytest.raises(TypeError, match='must be an int'):
        call(*arguments(), max_seqlen_k=width)
    assert not recorded


@pytest.mark.parametrize('width', [0, -1, 2**31])
def test_rejects_out_of_range_capacity(api, width):
    call, recorded, _ = api
    with pytest.raises(ValueError, match='INT32_MAX'):
        call(*arguments(), max_seqlen_k=width)
    assert not recorded


def test_compact_rejects_caller_output(api):
    call, recorded, _ = api
    with pytest.raises(ValueError, match='D_out is unsupported'):
        call(*arguments(), D_out=object(), max_seqlen_k=513)
    assert not recorded


@pytest.mark.parametrize('h,d', [(3, 128), (256, 128), (8, 64)])
def test_dense_preserves_python_shape_checks(api, h, d):
    call, recorded, _ = api
    with pytest.raises(AssertionError):
        call(*arguments(h=h, d=d))
    assert not recorded


def test_compact_preserves_native_shape_validation(api):
    call, recorded, _ = api
    args = arguments(h=3, d=64)
    call(*args, max_seqlen_k=1)
    assert recorded == [('compact', args + (17, 513, 3, 64, None, 1))]


@pytest.mark.parametrize('m,n', [(0, 513), (17, 0)])
def test_empty_shapes_still_reach_native_adapter(api, m, n):
    call, recorded, _ = api
    args = arguments(m=m, n=n)
    call(*args)
    assert recorded == [('dense', args + (m, n, 8, 128, None, True, None))]
