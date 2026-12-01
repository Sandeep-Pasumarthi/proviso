"""Presigned S3 uploads: the browser sends files straight to S3, not through the API.

The API signs an S3 POST policy instead of a plain presigned PUT URL, because
only a POST policy can make S3 itself refuse a file that is too large or is
not a PDF. The client posts the returned fields as a multipart form, with the
file as the last field, to the returned URL.
"""

from dataclasses import dataclass
from typing import Any, Final, Self

import boto3
from botocore.config import Config

from proviso_core.config import Settings

PDF_CONTENT_TYPE: Final = "application/pdf"


@dataclass(frozen=True, slots=True)
class PresignedPost:
    """Everything a client needs to upload one file.

    Attributes:
        url: Where to POST the multipart form.
        fields: Form fields to send before the file, unchanged.
    """

    url: str
    fields: dict[str, str]


class UploadSigner:
    """Signs size- and type-limited S3 POST uploads for one bucket."""

    def __init__(
        self, client: Any, bucket: str, max_bytes: int, expires_in: int
    ) -> None:
        """Wrap a boto3 S3 client.

        Args:
            client: A boto3 ``s3`` client.
            bucket: Bucket that uploads go to.
            max_bytes: Largest file S3 will accept.
            expires_in: Seconds the signature stays valid.
        """
        self._client = client
        self.bucket = bucket
        self.max_bytes = max_bytes
        self.expires_in = expires_in

    @classmethod
    def from_settings(cls, settings: Settings) -> Self | None:
        """Build a signer, or return None when no bucket is configured.

        Signing is local computation with the process's AWS credentials, so
        creating the client makes no network call.

        Args:
            settings: App settings.

        Returns:
            A signer, or None if PROVISO_DOCUMENTS_BUCKET is unset or empty.
        """
        if not settings.documents_bucket:
            return None
        # SigV4 with virtual-hosted addressing gives a regional URL, which
        # browsers can post to without an S3 redirect.
        client = boto3.client(
            "s3",
            region_name=settings.aws_region,
            config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
        )
        return cls(
            client,
            bucket=settings.documents_bucket,
            max_bytes=settings.max_upload_bytes,
            expires_in=settings.upload_url_ttl_seconds,
        )

    def presign_pdf(self, key: str) -> PresignedPost:
        """Sign an upload of one PDF to the given key.

        Args:
            key: S3 object key the file must be stored under.

        Returns:
            The URL and form fields for the upload.

        Raises:
            botocore.exceptions.NoCredentialsError: If no AWS credentials are
                available to sign with.
        """
        post = self._client.generate_presigned_post(
            self.bucket,
            key,
            Fields={"Content-Type": PDF_CONTENT_TYPE},
            Conditions=[
                {"Content-Type": PDF_CONTENT_TYPE},
                ["content-length-range", 1, self.max_bytes],
            ],
            ExpiresIn=self.expires_in,
        )
        return PresignedPost(url=post["url"], fields=dict(post["fields"]))
