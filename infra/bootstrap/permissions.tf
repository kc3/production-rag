# What the deploy role may do, and the most that any role it creates may do.
#
# The deploy role creates the app's IAM roles. Without a limit it could create an
# administrator and use it, so it may only create roles named <project>-app-* that
# carry the permissions boundary below, and it cannot edit itself or the boundary.

locals {
  iam          = "arn:aws:iam::${local.account_id}"
  app_roles    = "${local.iam}:role/${var.project}-app-*"
  raw_bucket   = "arn:aws:s3:::${var.project}-raw-${local.account_id}"
  regional     = "${var.region}:${local.account_id}"
  app_secrets  = "arn:aws:secretsmanager:${local.regional}:secret:${var.project}*"
  rds_secrets  = "arn:aws:secretsmanager:${local.regional}:secret:rds!*" # RDS-managed passwords
  app_logs     = "arn:aws:logs:${local.regional}:log-group:/${var.project}*"
  schedules    = "arn:aws:scheduler:${local.regional}:schedule/*/${var.project}*"
  app_budgets  = "arn:aws:budgets::${local.account_id}:budget/${var.project}*"
  state_object = "${aws_s3_bucket.state.arn}/app/terraform.tfstate"
}

data "aws_iam_policy_document" "deploy" {
  statement {
    sid       = "StateList"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.state.arn]
  }

  statement {
    sid       = "StateReadWrite"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = [local.state_object, "${local.state_object}.tflock"]
  }

  statement {
    sid       = "StateUnlock"
    actions   = ["s3:DeleteObject"]
    resources = ["${local.state_object}.tflock"]
  }

  statement {
    sid       = "ImageLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "ImagePush"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:CompleteLayerUpload",
      "ecr:DescribeImages",
      "ecr:DescribeRepositories",
      "ecr:GetDownloadUrlForLayer",
      "ecr:InitiateLayerUpload",
      "ecr:ListTagsForResource",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    resources = [aws_ecr_repository.app.arn]
  }

  # Many actions in these services take no resource ARN at creation time, so they
  # are limited by region instead.
  statement {
    sid = "NetworkAndCompute"
    actions = [
      "ec2:*",
      "ecs:*",
      "elasticloadbalancing:*",
      "rds:*",
    ]
    resources = ["*"]

    condition {
      test     = "StringEquals"
      variable = "aws:RequestedRegion"
      values   = [var.region]
    }
  }

  # The stack has no EC2 instances; a leaked token must not be able to start any.
  statement {
    sid    = "NoInstances"
    effect = "Deny"
    actions = [
      "ec2:CreateFleet",
      "ec2:RequestSpotFleet",
      "ec2:RequestSpotInstances",
      "ec2:RunInstances",
    ]
    resources = ["*"]
  }

  statement {
    sid = "NamedResources"
    actions = [
      "budgets:*",
      "logs:*",
      "s3:*",
      "scheduler:*",
      "secretsmanager:*",
    ]
    resources = [
      local.app_budgets,
      local.app_logs,
      local.app_secrets,
      local.raw_bucket,
      "${local.raw_bucket}/*",
      local.rds_secrets,
      local.schedules,
    ]
  }

  statement {
    sid = "Lookups"
    actions = [
      "kms:DescribeKey", # RDS checks the key that encrypts its managed password
      "logs:DescribeLogGroups",
      "secretsmanager:GetRandomPassword",
    ]
    resources = ["*"]
  }

  statement {
    sid = "AppRolesWithBoundary"
    actions = [
      "iam:AttachRolePolicy",
      "iam:CreateRole",
      "iam:DeleteRolePolicy",
      "iam:DetachRolePolicy",
      "iam:PutRolePermissionsBoundary",
      "iam:PutRolePolicy",
    ]
    resources = [local.app_roles]

    condition {
      test     = "StringEquals"
      variable = "iam:PermissionsBoundary"
      values   = [aws_iam_policy.app_boundary.arn]
    }
  }

  statement {
    sid = "AppRolesManage"
    actions = [
      "iam:DeleteRole",
      "iam:GetRole",
      "iam:GetRolePolicy",
      "iam:ListAttachedRolePolicies",
      "iam:ListInstanceProfilesForRole",
      "iam:ListRolePolicies",
      "iam:ListRoleTags",
      "iam:TagRole",
      "iam:UntagRole",
      "iam:UpdateAssumeRolePolicy",
      "iam:UpdateRole",
      "iam:UpdateRoleDescription",
    ]
    resources = [local.app_roles]
  }

  statement {
    sid       = "AppRolesPass"
    actions   = ["iam:PassRole"]
    resources = [local.app_roles]

    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["ecs-tasks.amazonaws.com", "scheduler.amazonaws.com"]
    }
  }

  statement {
    sid       = "ServiceLinkedRoles"
    actions   = ["iam:CreateServiceLinkedRole"]
    resources = ["${local.iam}:role/aws-service-role/*"]

    condition {
      test     = "StringEquals"
      variable = "iam:AWSServiceName"
      values = [
        "ecs.amazonaws.com",
        "elasticloadbalancing.amazonaws.com",
        "rds.amazonaws.com",
      ]
    }
  }
}

# A boundary grants nothing: a role gets only what its own policies and this allow.
resource "aws_iam_policy" "app_boundary" {
  name        = "${var.project}-app-boundary"
  description = "Upper limit for every role created by the ${var.project} deploy role"
  policy      = data.aws_iam_policy_document.app_boundary.json
}

data "aws_iam_policy_document" "app_boundary" {
  statement {
    sid = "Models"
    actions = [
      "bedrock:InvokeModel",
      "bedrock:InvokeModelWithResponseStream",
    ]
    resources = ["*"]
  }

  statement {
    sid       = "RawFilings"
    actions   = ["s3:GetObject", "s3:ListBucket", "s3:PutObject"]
    resources = [local.raw_bucket, "${local.raw_bucket}/*"]
  }

  statement {
    sid       = "Secrets"
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [local.app_secrets, local.rds_secrets]
  }

  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = [local.app_logs]
  }

  statement {
    sid       = "ImageLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "ImagePull"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
    ]
    resources = [aws_ecr_repository.app.arn]
  }

  # Scheduled sleep: stop the database and scale the service to zero.
  statement {
    sid     = "Sleep"
    actions = ["ecs:UpdateService", "rds:StopDBInstance"]
    resources = [
      "arn:aws:ecs:${local.regional}:service/${var.project}*",
      "arn:aws:rds:${local.regional}:db:${var.project}*",
    ]
  }
}
