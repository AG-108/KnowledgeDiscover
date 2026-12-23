"""Availability checks must accept the same wrapper options as supervised fitting."""
from types import SimpleNamespace
from copy import deepcopy

from kd.benchmark_compatibility import _runtime


def test_sisso_availability_receives_constructor_options_and_preserves_case():
    calls = []

    class NativeSisso:
        def __init__(self, n_dim, allowed_ops):
            calls.append((n_dim, allowed_ops))

        def check_available(self):
            calls.append('native availability checked')

    params = {'n_dim': 2, 'allowed_ops': ['add', 'mult'],
              'use_dataset_function_set': True, 'search_space_policy': 'declared'}
    before = deepcopy(params)
    runner = SimpleNamespace(__file__=__file__, _new_model=lambda model, options: NativeSisso(**options))
    result = _runtime(runner, 'sisso', params)
    assert result['status'] == 'ok', result
    assert calls == [(2, ['add', 'mult']), 'native availability checked']
    assert params == before
