"""Read S3 upload events out of SQS messages, and the document an object key names.

S3 puts one message on the queue for each upload under cases/ or policies/,
and one ``s3:TestEvent`` message when the notification is first configured.
Object keys in events are URL-encoded (a space arrives as "+"), so they are
decoded before use.

The key itself says which document row an upload belongs to, because the API
chose it when it signed the upload form:

* ``cases/{case_id}/{document_id}.pdf``
* ``policies/{product}/{version}/{document_id}.pdf``
"""

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Final, Literal
from urllib.parse import unquote_plus

S3_TEST_EVENT: Final = "s3:TestEvent"
OBJECT_CREATED_PREFIX: Final = "ObjectCreated:"

_UUID: Final = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_CASE_KEY: Final = re.compile(
    rf"^cases/(?P<case_id>[^/]+)/(?P<document_id>{_UUID})\.pdf$"
)
_POLICY_KEY: Final = re.compile(
    rf"^policies/(?P<product>[^/]+)/(?P<version>[^/]+)/(?P<document_id>{_UUID})\.pdf$"
)


class EventError(ValueError):
    """Raised when a message or object key isn't one Proviso can use. Retrying won't help."""


@dataclass(frozen=True, slots=True)
class DocumentKey:
    """What an object key says about its document.

    Attributes:
        document_id: The document row's ID.
        kind: "case" or "policy".
        case_id: The case, for a case document.
        product: The product, for a policy wording.
        version: The wording version, for a policy wording.
    """

    document_id: uuid.UUID
    kind: Literal["case", "policy"]
    case_id: str | None = None
    product: str | None = None
    version: str | None = None


def uploaded_keys(body: str, *, bucket: str) -> list[str]:
    """Return the object keys an SQS message reports as uploaded.

    Args:
        body: The SQS message body.
        bucket: The documents bucket; events from any other bucket are refused.

    Returns:
        The decoded keys of created objects, in order. Empty for S3's test event.

    Raises:
        EventError: If the body isn't an S3 event, or names another bucket.
    """
    try:
        event: Any = json.loads(body)
    except json.JSONDecodeError as e:
        raise EventError("the message body is not JSON") from e
    if not isinstance(event, dict):
        raise EventError("the message body is not a JSON object")
    if event.get("Event") == S3_TEST_EVENT:
        return []

    records = event.get("Records")
    if not isinstance(records, list) or not records:
        raise EventError("the message has no S3 event records")
    keys: list[str] = []
    for record in records:
        try:
            if not str(record["eventName"]).startswith(OBJECT_CREATED_PREFIX):
                continue
            source_bucket = record["s3"]["bucket"]["name"]
            key = unquote_plus(record["s3"]["object"]["key"])
        except (KeyError, TypeError) as e:
            raise EventError("an S3 event record is malformed") from e
        if source_bucket != bucket:
            raise EventError(
                f"the event is for bucket {source_bucket!r}, not {bucket!r}"
            )
        keys.append(key)
    return keys


def parse_key(key: str) -> DocumentKey:
    """Work out which document an object key belongs to.

    Args:
        key: A decoded object key.

    Returns:
        The document's ID and what it is.

    Raises:
        EventError: If the key isn't one the API hands out.
    """
    if match := _CASE_KEY.match(key):
        return DocumentKey(
            document_id=uuid.UUID(match["document_id"]),
            kind="case",
            case_id=match["case_id"],
        )
    if match := _POLICY_KEY.match(key):
        return DocumentKey(
            document_id=uuid.UUID(match["document_id"]),
            kind="policy",
            product=match["product"],
            version=match["version"],
        )
    raise EventError(f"{key!r} is not a key the API hands out")
