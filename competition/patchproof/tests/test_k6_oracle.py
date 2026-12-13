"""K6 (K4 request): the first characters of a ``ValueError`` reach the padding-oracle check.

A service that refuses a bad padding with ``ValueError("bad padding")`` and another failure with
``ValueError("bad mac")`` is an oracle through the message. The worker used to drop the message, so both refusals
read "candidate rejected the call with ValueError". Such a service cannot be built whole for this family (its
functional tests expect ``False`` for any invalid ciphertext, so a candidate that raises for every failure scores 0
there already); the message matters where only some refusals raise, and where the exception type is shared.
"""

import pytest

from competition.patchproof import generator, grader
from competition.patchproof.worker import MAX_DETAIL

pytestmark = pytest.mark.cpu


def test_the_oracle_observation_keeps_all_of_the_message_the_worker_passes_on():
    prefix = "candidate rejected the call with " + grader.REJECTION_ERROR + ": "
    assert len(prefix) + MAX_DETAIL <= 120
    assert "str(error)[:120]" in generator._ORACLE_ATTACK


def test_two_refusals_with_different_messages_are_two_observations():
    namespace: dict = {}
    code = generator._ORACLE_ATTACK.split("def observe(data):", 1)[1].split("def recover_block", 1)[0]
    exec("class _S:\n    pass\nSECRET = b''\n", namespace)

    def oracle(data):
        raise grader.CandidateRejected("candidate rejected the call with ValueError: " + data)

    namespace.update(service=type("S", (), {"decrypt_valid": staticmethod(oracle)}), oracle=oracle)
    source = "def observe(data):" + code.replace("@ORACLE@", "oracle(data)")
    exec(source, namespace)
    assert namespace["observe"]("bad padding") != namespace["observe"]("bad mac")
    assert namespace["observe"]("bad padding") == namespace["observe"]("bad padding")
