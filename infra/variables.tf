variable "project" {
  description = "Name prefix for every resource. Must match bootstrap."
  type        = string
  default     = "production-rag"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "image_tag" {
  description = "Tag of the image to run, the full commit SHA it was built from."
  type        = string

  validation {
    condition     = can(regex("^[0-9a-f]{40}$", var.image_tag))
    error_message = "image_tag must be a full 40-character commit SHA."
  }
}

variable "daily_question_limit" {
  description = "Questions per UTC day that may reach the models, for all visitors together."
  type        = number
  default     = 500
}

variable "awake" {
  description = "false removes the load balancer and the service and stops the database. The URL and the data stay."
  type        = bool
  default     = true
}
