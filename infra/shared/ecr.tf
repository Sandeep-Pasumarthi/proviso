resource "aws_ecr_repository" "app" {
  for_each = toset(["api", "worker"])

  name                 = "proviso-${each.key}"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "app" {
  for_each   = aws_ecr_repository.app
  repository = each.value.name

  policy = jsonencode({
    rules = [
      # Never expire the bootstrap tag: the morning terraform apply starts from it.
      {
        rulePriority = 1
        description  = "Keep the bootstrap image"
        selection = {
          tagStatus      = "tagged"
          tagPatternList = ["bootstrap"]
          countType      = "imageCountMoreThan"
          countNumber    = 1
        }
        action = { type = "expire" }
      },
      {
        rulePriority = 2
        description  = "Keep the last 20 images"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 20
        }
        action = { type = "expire" }
      },
    ]
  })
}