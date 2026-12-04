"""OCR for image-only pages: an interface and an Amazon Textract implementation.

The parser depends only on the OcrEngine protocol, so tests pass a fake and the
worker passes Textract. Textract's synchronous DetectDocumentText call takes one
page image of up to 10 MB, which is exactly what the parser sends.
"""

from typing import Any, Final, Protocol, Self

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

TEXTRACT_MAX_IMAGE_BYTES: Final = 10 * 1024 * 1024
TEXTRACT_CONNECT_TIMEOUT_S: Final = 5
TEXTRACT_READ_TIMEOUT_S: Final = 60
TEXTRACT_MAX_ATTEMPTS: Final = 4


class OcrError(RuntimeError):
    """Raised when OCR fails. The input may be fine, so the caller can retry later."""


class OcrImageTooLargeError(OcrError):
    """Raised when a page image exceeds Textract's size limit. Permanent; retrying won't help."""


class OcrEngine(Protocol):
    """Anything that turns one page image into text."""

    def image_to_text(self, image: bytes) -> str:
        """Return the text in a PNG or JPEG page image, one line per text line."""
        ...


class TextractOcr:
    """OcrEngine backed by Amazon Textract DetectDocumentText."""

    def __init__(self, client: Any) -> None:
        """Wrap an existing boto3 Textract client.

        Args:
            client: A boto3 ``textract`` client.
        """
        self._client = client

    @classmethod
    def create(cls, region: str | None = None) -> Self:
        """Build a Textract client with timeouts and bounded retries.

        Credentials and, when ``region`` is None, the region come from the
        usual AWS chain: AWS_PROFILE locally, the task role in ECS.

        Args:
            region: AWS region, or None to use the configured default.

        Returns:
            A TextractOcr ready to use.
        """
        config = Config(
            connect_timeout=TEXTRACT_CONNECT_TIMEOUT_S,
            read_timeout=TEXTRACT_READ_TIMEOUT_S,
            retries={"max_attempts": TEXTRACT_MAX_ATTEMPTS, "mode": "standard"},
        )
        return cls(boto3.client("textract", region_name=region, config=config))

    def image_to_text(self, image: bytes) -> str:
        """Run DetectDocumentText on one page image.

        Args:
            image: PNG or JPEG bytes of a single page.

        Returns:
            The detected lines, joined with newlines, in Textract's reading order.

        Raises:
            OcrImageTooLargeError: If the image exceeds TEXTRACT_MAX_IMAGE_BYTES.
            OcrError: If the Textract call fails.
        """
        if len(image) > TEXTRACT_MAX_IMAGE_BYTES:
            raise OcrImageTooLargeError(
                f"page image is {len(image)} bytes; Textract accepts at most "
                f"{TEXTRACT_MAX_IMAGE_BYTES}"
            )
        try:
            response = self._client.detect_document_text(Document={"Bytes": image})
        except (BotoCoreError, ClientError) as e:
            raise OcrError("Textract DetectDocumentText failed") from e
        return "\n".join(
            block["Text"]
            for block in response.get("Blocks", [])
            if block.get("BlockType") == "LINE"
        )
