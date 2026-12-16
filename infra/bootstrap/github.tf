# GitHub Actions exchanges a short-lived OIDC token for credentials of the deploy
# role, so no AWS keys are stored in GitHub.

locals {
  github_owner = split("/", var.github_repository)[0]
  github_name  = split("/", var.github_repository)[1]

  # By ID, so a recreated or renamed repository does not qualify.
  github_repository_subject = join("", [
    "repo:${local.github_owner}@${var.github_owner_id}",
    "/${local.github_name}@${var.github_repository_id}",
  ])

  # Exact match: only jobs that run in the protected environment may deploy.
  github_subject = "${local.github_repository_subject}:environment:${var.github_environment}"
}

# One per AWS account and shared by every repository that deploys to it, so this
# stack looks it up instead of owning it.
data "aws_iam_openid_connect_provider" "github" {
  url = "https://token.actions.githubusercontent.com"
}

data "aws_iam_policy_document" "deploy_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [data.aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = [local.github_subject]
    }
  }
}

resource "aws_iam_role" "deploy" {
  name               = "${var.project}-deploy"
  description        = "GitHub Actions deploys of ${var.github_repository} (${var.github_environment} environment only)"
  assume_role_policy = data.aws_iam_policy_document.deploy_trust.json
}

resource "aws_iam_policy" "deploy" {
  name   = "${var.project}-deploy"
  policy = data.aws_iam_policy_document.deploy.json
}

# Exclusive: any other policy attached to the role, by hand or otherwise, is removed
# on the next apply.
resource "aws_iam_role_policy_attachments_exclusive" "deploy" {
  role_name   = aws_iam_role.deploy.name
  policy_arns = [aws_iam_policy.deploy.arn]
}

resource "aws_iam_role_policies_exclusive" "deploy" {
  role_name    = aws_iam_role.deploy.name
  policy_names = []
}
