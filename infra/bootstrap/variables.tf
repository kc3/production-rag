variable "project" {
  description = "Name prefix for every resource."
  type        = string
  default     = "production-rag"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "github_repository" {
  description = "owner/name of the repository allowed to deploy."
  type        = string
  default     = "kc3/production-rag"
}

# Repositories created after 15 July 2026 get OIDC subjects that carry these IDs.
# Both are public: gh api repos/OWNER/NAME --jq '.owner.id, .id'
variable "github_owner_id" {
  type    = number
  default = 3487529
}

variable "github_repository_id" {
  type    = number
  default = 1451708407
}

variable "github_environment" {
  description = "GitHub environment whose jobs may assume the deploy role."
  type        = string
  default     = "prod"
}
