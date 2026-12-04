# Ingestion worker: takes upload events from SQS, parses and chunks the PDF and
# writes the chunks to Pinecone. The loop itself arrives in Day 3 Step 6; until
# then the service runs 0 tasks (var.worker_desired_count).

resource "aws_cloudwatch_log_group" "worker" {
  name              = "/ecs/${local.name}/worker"
  retention_in_days = 14
}

resource "aws_iam_role" "worker_task" {
  name               = "${local.name}-worker-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

data "aws_iam_policy_document" "worker_task" {
  statement {
    sid     = "ReadUploadedDocuments"
    actions = ["s3:GetObject"]
    resources = [
      "${aws_s3_bucket.documents.arn}/cases/*",
      "${aws_s3_bucket.documents.arn}/policies/*",
    ]
  }

  statement {
    sid = "ConsumeIngestQueue"
    actions = [
      "sqs:ReceiveMessage",
      "sqs:DeleteMessage",
      "sqs:ChangeMessageVisibility",
      "sqs:GetQueueAttributes",
    ]
    resources = [aws_sqs_queue.ingest.arn]
  }

  # Permanent failures are copied to the DLQ with the reason attached.
  statement {
    sid       = "DeadLetterPermanentFailures"
    actions   = ["sqs:SendMessage"]
    resources = [aws_sqs_queue.ingest_dlq.arn]
  }

  # DetectDocumentText has no resource-level permissions, so "*" is the only option.
  statement {
    sid       = "OcrScannedPages"
    actions   = ["textract:DetectDocumentText"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "worker_task" {
  name   = "ingest-documents"
  role   = aws_iam_role.worker_task.id
  policy = data.aws_iam_policy_document.worker_task.json
}

resource "aws_ecs_task_definition" "worker" {
  family                   = "${local.name}-worker"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  # PyMuPDF renders scanned pages to images for OCR; 1 GB leaves headroom.
  cpu                = 512
  memory             = 1024
  execution_role_arn = aws_iam_role.task_execution.arn
  task_role_arn      = aws_iam_role.worker_task.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  container_definitions = jsonencode([{
    name      = "worker"
    image     = "${data.aws_ecr_repository.worker.repository_url}:${var.worker_image_tag}"
    essential = true
    # Lets an OCR job finish or release its message after SIGTERM.
    stopTimeout = 120

    environment = [
      { name = "PROVISO_ENV", value = var.env },
      { name = "PROVISO_AWS_REGION", value = var.region },
      { name = "PROVISO_DOCUMENTS_BUCKET", value = aws_s3_bucket.documents.bucket },
      { name = "PROVISO_INGEST_QUEUE_URL", value = aws_sqs_queue.ingest.url },
      { name = "PROVISO_INGEST_DLQ_URL", value = aws_sqs_queue.ingest_dlq.url },
      { name = "PROVISO_PINECONE_INDEX", value = local.name },
    ]

    secrets = [
      { name = "PROVISO_DATABASE_URL", valueFrom = aws_secretsmanager_secret.database_url.arn },
      { name = "PROVISO_PINECONE_API_KEY", valueFrom = data.aws_secretsmanager_secret.pinecone_api_key.arn },
    ]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.worker.name
        awslogs-region        = var.region
        awslogs-stream-prefix = "worker"
      }
    }
  }])
}

resource "aws_ecs_service" "worker" {
  name            = "worker"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.worker.arn
  desired_count   = var.worker_desired_count
  launch_type     = "FARGATE"

  network_configuration {
    subnets         = module.vpc.public_subnets
    security_groups = [aws_security_group.worker.id]
    # No NAT gateway: a public IP is how the task reaches SQS, S3, Textract and Pinecone.
    assign_public_ip = true
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  # The Deploy workflow owns which revision runs, as for the API.
  lifecycle {
    ignore_changes = [task_definition]
  }
}