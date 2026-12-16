# The application stack. Applied by .github/workflows/deploy.yml as the deploy role
# created in bootstrap/. See README.md for the layout and for sleep and wake.

terraform {
  required_version = ">= 1.11" # write-only arguments keep the password out of state

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.7"
    }
  }

  # terraform init -backend-config="bucket=production-rag-tfstate-<account id>"
  backend "s3" {
    key          = "app/terraform.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project   = var.project # lowercase: the active cost allocation tag
      ManagedBy = "terraform"
      Stack     = "app"
    }
  }
}

data "aws_caller_identity" "current" {}

data "aws_ecr_repository" "app" {
  name = var.project
}

locals {
  account_id = data.aws_caller_identity.current.account_id
  # Required on every role this stack creates (bootstrap/permissions.tf).
  boundary_arn = "arn:aws:iam::${local.account_id}:policy/${var.project}-app-boundary"
  api_port     = 8000
}
