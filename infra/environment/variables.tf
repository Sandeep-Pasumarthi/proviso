variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "env" {
  type = string
}

variable "api_image_tag" {
  type    = string
  default = "bootstrap"
}

variable "worker_image_tag" {
  description = "Worker image tag Terraform starts with; the Deploy workflow replaces it."
  type        = string
  default     = "bootstrap"
}

variable "worker_desired_count" {
  description = "Worker tasks to run. 0 until the ingestion loop exists (Day 3 Step 6)."
  type        = number
  default     = 0

  validation {
    condition     = var.worker_desired_count >= 0
    error_message = "worker_desired_count can't be negative."
  }
}

variable "upload_dev_origins" {
  description = "Extra browser origins allowed to post uploads to S3, such as the local web dev server."
  type        = list(string)
  default     = ["http://localhost:5173"]
}

locals {
  name = "proviso-${var.env}"
}