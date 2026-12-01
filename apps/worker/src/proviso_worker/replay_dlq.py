"""Move every message in the ingest dead-letter queue back to the ingest queue.

Run this after fixing whatever made the messages fail, so the worker tries
them again:
    uv run python -m proviso_worker.replay_dlq

It uses SQS's own message move task, which moves messages in the order they
arrived and removes each from the DLQ only once it is on the ingest queue.
Needs PROVISO_INGEST_QUEUE_URL, PROVISO_INGEST_DLQ_URL and AWS credentials
(your AWS_PROFILE).
"""

import logging
import sys
import time
from typing import Any, Final

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from proviso_core.config import get_settings

logger = logging.getLogger(__name__)

MOVE_RATE_PER_S: Final = 10
POLL_INTERVAL_S: Final = 5
MAX_WAIT_S: Final = 600
CONNECT_TIMEOUT_S: Final = 5
READ_TIMEOUT_S: Final = 30
FINISHED_BADLY: Final = frozenset({"FAILED", "CANCELLED"})


class ReplayError(RuntimeError):
    """Raised when the move task can't start, fails or takes too long."""


def replay(sqs: Any, dlq_url: str, queue_url: str) -> int:
    """Move all DLQ messages back to the ingest queue and wait for it to finish.

    Args:
        sqs: A boto3 ``sqs`` client.
        dlq_url: The dead-letter queue.
        queue_url: The ingest queue the messages go back to.

    Returns:
        How many messages were moved.

    Raises:
        ReplayError: If the move task fails, is cancelled or takes too long.
    """
    waiting = int(_attribute(sqs, dlq_url, "ApproximateNumberOfMessages"))
    if waiting == 0:
        logger.info("the DLQ is empty; nothing to replay")
        return 0
    dlq_arn = _attribute(sqs, dlq_url, "QueueArn")
    logger.info("moving about %d messages back to the ingest queue", waiting)
    sqs.start_message_move_task(
        SourceArn=dlq_arn,
        DestinationArn=_attribute(sqs, queue_url, "QueueArn"),
        MaxNumberOfMessagesPerSecond=MOVE_RATE_PER_S,
    )

    deadline = time.monotonic() + MAX_WAIT_S
    while time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL_S)
        tasks = sqs.list_message_move_tasks(SourceArn=dlq_arn, MaxResults=1)
        task = tasks["Results"][0]
        status = task["Status"]
        if status == "COMPLETED":
            return int(task.get("ApproximateNumberOfMessagesMoved", 0))
        if status in FINISHED_BADLY:
            raise ReplayError(
                f"the move task ended {status}: {task.get('FailureReason')}"
            )
    raise ReplayError(f"the move task was still running after {MAX_WAIT_S} s")


def _attribute(sqs: Any, queue_url: str, name: str) -> str:
    """One attribute of a queue."""
    response = sqs.get_queue_attributes(QueueUrl=queue_url, AttributeNames=[name])
    return response["Attributes"][name]


def main() -> None:
    """Replay the ingest DLQ for the configured environment."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    settings = get_settings()
    if not (settings.ingest_queue_url and settings.ingest_dlq_url):
        sys.exit("Set PROVISO_INGEST_QUEUE_URL and PROVISO_INGEST_DLQ_URL first.")
    sqs = boto3.client(
        "sqs",
        region_name=settings.aws_region,
        config=Config(connect_timeout=CONNECT_TIMEOUT_S, read_timeout=READ_TIMEOUT_S),
    )
    try:
        moved = replay(sqs, settings.ingest_dlq_url, settings.ingest_queue_url)
    except (BotoCoreError, ClientError, ReplayError) as e:
        sys.exit(f"replay failed: {e}")
    logger.info("moved %d messages back to the ingest queue", moved)


if __name__ == "__main__":
    main()
