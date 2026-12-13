"""The validator is the gate: every template family must produce a task whose
hidden tests behave exactly as required on the vulnerable source and the
reference fix. One variant per family keeps this CPU test fast."""

import pytest

from competition.patchproof.generator import FAMILY_BUILDERS, build_templates, to_task, validate_task
from competition.patchproof.grader import inspect_source

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("family", sorted(FAMILY_BUILDERS))
def test_template_family_validates(family):
    template = build_templates([family], 1, seed=20261205)[0]
    task = to_task(template, 0, "train")
    for source in (task["vulnerable_source"], task["reference_fix"]):
        inspect_source(task, source)
    detail = validate_task(task, backend="unsafe-local")
    assert not detail["errors"], detail["errors"]
    assert detail["valid"], detail
