data "aws_caller_identity" "current" {}

data "aws_ecr_repository" "api" {
  name = "proviso-api"
}

data "aws_ecr_repository" "worker" {
  name = "proviso-worker"
}

# Created in infra/shared with its value set by hand, so it survives the nightly destroy.
data "aws_secretsmanager_secret" "pinecone_api_key" {
  name = "proviso/pinecone-api-key"
}

data "aws_secretsmanager_secret" "upload_api_key" {
  name = "proviso/upload-api-key"
}