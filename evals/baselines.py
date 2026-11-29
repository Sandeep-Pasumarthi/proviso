"""Stub systems that exercise the eval harness before the agent exists (Step 10).

    uv run python -m evals.baselines

writes evals/stubs/<name>.jsonl for four stubs:

    oracle    the designed labels, deciding clauses and evidence pages; every metric should be perfect
    escalate  always Escalate and retrieves nothing; the do-nothing baseline
    random    seeded random decisions, versions and retrieval; the chance baseline
    astra     Astra's blind labels (decision, version, payment, cited clauses); no retrieval or evidence
"""

import random
from collections.abc import Callable, Sequence
from pathlib import Path

from evals.compare import load_labels
from evals.content import load_content
from evals.design import (
    DECISIONS,
    VERSIONS,
    CaseTuple,
    _catalogue_ids,  # pyright: ignore[reportPrivateUsage]
    load_cases,
)
from evals.run import PageRef, Prediction, write_predictions

STUBS_DIR = Path("evals/stubs")
RANDOM_SEED = 7
RANDOM_RETRIEVED = 10


def oracle(cases: Sequence[CaseTuple]) -> list[Prediction]:
    """Predict exactly what each tuple and its evidence say."""
    predictions: list[Prediction] = []
    for case in cases:
        evidence = load_content(case.case_id).evidence
        pairs = sorted({(e.doc_id, e.page) for e in evidence})
        pages = [PageRef(doc_id=doc_id, page=page) for doc_id, page in pairs]
        predictions.append(
            Prediction(
                case_id=case.case_id,
                decision=case.expected_decision,
                version=case.version,
                payment=case.additional_payment,
                retrieved=list(case.deciding_clauses),
                cited_clauses=list(case.deciding_clauses),
                cited_evidence=pages,
            )
        )
    return predictions


def escalate(cases: Sequence[CaseTuple]) -> list[Prediction]:
    """Escalate every case without retrieving anything."""
    return [Prediction(case_id=case.case_id, decision="Escalate") for case in cases]


def random_choice(cases: Sequence[CaseTuple]) -> list[Prediction]:
    """Pick a random decision and version, and retrieve random clauses of the right product."""
    rng = random.Random(RANDOM_SEED)
    catalogue = sorted(_catalogue_ids())
    predictions: list[Prediction] = []
    for case in cases:
        pool = [i for i in catalogue if i.startswith(f"{case.product}:")]
        predictions.append(
            Prediction(
                case_id=case.case_id,
                decision=rng.choice(DECISIONS),  # pyright: ignore[reportArgumentType]
                version=rng.choice(VERSIONS),  # pyright: ignore[reportArgumentType]
                retrieved=rng.sample(pool, RANDOM_RETRIEVED),
            )
        )
    return predictions


def astra(cases: Sequence[CaseTuple]) -> list[Prediction]:
    """Turn Astra's blind labels into predictions."""
    labels = load_labels()
    return [
        Prediction(
            case_id=case.case_id,
            decision=label.decision,
            version=None if label.version == "unknown" else label.version,
            payment=label.payment,
            cited_clauses=label.clauses,
        )
        for case in cases
        if (label := labels.get(case.case_id)) is not None
    ]


STUBS: dict[str, Callable[[Sequence[CaseTuple]], list[Prediction]]] = {
    "oracle": oracle,
    "escalate": escalate,
    "random": random_choice,
    "astra": astra,
}


def main() -> None:
    """Write every stub's predictions for all cases."""
    cases = sorted(load_cases(), key=lambda c: c.case_id)
    for name, make in STUBS.items():
        path = STUBS_DIR / f"{name}.jsonl"
        write_predictions(path, make(cases))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
