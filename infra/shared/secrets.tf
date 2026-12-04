resource "aws_secretsmanager_secret" "pinecone_api_key" {
  name                    = "proviso/pinecone-api-key"
  description             = "Pinecone API key for the ingestion worker. Value set by hand."
  recovery_window_in_days = 7
}

resource "aws_secretsmanager_secret" "upload_api_key" {
  name                    = "proviso/upload-api-key"
  description             = "Shared secret for the document API (D12, until Day 7 JWT). Value set by hand."
  recovery_window_in_days = 7
}