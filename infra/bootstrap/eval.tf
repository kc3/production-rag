# The role that .github/workflows/eval.yml assumes to score pull requests. It runs code
# that has not been reviewed yet, so it can only call the models and read the stored
# filings. It is separate from the deploy role and cannot change anything.

locals {
  eval_subject = "${local.github_repository_subject}:environment:${var.github_eval_environment}"
}

data "aws_iam_policy_document" "eval_trust" {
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
      values   = [local.eval_subject]
    }
  }
}

resource "aws_iam_role" "eval" {
  name                 = "${var.project}-eval"
  description          = "Evaluation runs of ${var.github_repository} (${var.github_eval_environment} environment only)"
  assume_role_policy   = data.aws_iam_policy_document.eval_trust.json
  max_session_duration = 7200 # building the index and scoring can take over an hour
}

data "aws_iam_policy_document" "eval" {
  # The three models the app uses (see infra/iam.tf) and the Sonnet judge. Claude goes
  # through global inference profiles, which also need access to the model itself in
  # whichever region serves the request.
  statement {
    sid     = "Models"
    actions = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    resources = [
      "arn:aws:bedrock:${var.region}::foundation-model/amazon.titan-embed-text-v2:0",
      "arn:aws:bedrock:${var.region}::foundation-model/cohere.rerank-v3-5:0",
      "arn:aws:bedrock:*::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0",
      "arn:aws:bedrock:*::foundation-model/anthropic.claude-sonnet-4-6",
      "arn:aws:bedrock:${local.regional}:inference-profile/global.anthropic.claude-haiku-4-5-20251001-v1:0",
      "arn:aws:bedrock:${local.regional}:inference-profile/global.anthropic.claude-sonnet-4-6",
    ]
  }

  statement {
    sid       = "ListFilings"
    actions   = ["s3:ListBucket"]
    resources = [local.raw_bucket]
  }

  statement {
    sid       = "ReadFilings"
    actions   = ["s3:GetObject"]
    resources = ["${local.raw_bucket}/raw/*"]
  }
}

resource "aws_iam_role_policy" "eval" {
  name   = "eval"
  role   = aws_iam_role.eval.id
  policy = data.aws_iam_policy_document.eval.json
}

# Exclusive: any other policy on the role is removed on the next apply.
resource "aws_iam_role_policies_exclusive" "eval" {
  role_name    = aws_iam_role.eval.name
  policy_names = [aws_iam_role_policy.eval.name]
}

resource "aws_iam_role_policy_attachments_exclusive" "eval" {
  role_name   = aws_iam_role.eval.name
  policy_arns = []
}
