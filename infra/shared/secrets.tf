resource "aws_secretsmanager_secret" "pinecone_api_key" {
  name                    = "proviso/pinecone-api-key"
  description             = "Pinecone API key for the ingestion worker. Value set by hand."
  recovery_window_in_days = 7
}