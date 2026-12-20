"""Repository-wide differential fixture; all Stage 1 case IDs are preserved."""

import pytest

from scripts.differential import Case, run_case


@pytest.fixture
def compare(request):
    def check(api, inputs, reference, candidate, *, errors=None, postcheck=None):
        return run_case(
            Case(test_id=request.node.nodeid, api_id=api),
            inputs, reference, candidate, errors=errors, postcheck=postcheck,
        )
    return check
