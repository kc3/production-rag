# Three roles: ECS starts tasks with `execution`, the application code runs as `task`,
# and EventBridge Scheduler uses `scheduler`. All carry the permissions boundary.

data "aws_iam_policy_document" "trust" {
  for_each = {
    execution = "ecs-tasks.amazonaws.com"
    task      = "ecs-tasks.amazonaws.com"
    scheduler = "scheduler.amazonaws.com"
  }

  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = [each.value]
    }

    # AWS documents this check for task and scheduler roles, not for execution roles.
    dynamic "condition" {
      for_each = each.key == "execution" ? [] : [local.account_id]

      content {
        test     = "StringEquals"
        variable = "aws:SourceAccount"
        values   = [condition.value]
      }
    }
  }
}

# --- Execution: pull the image, read the password, write logs ----------------

resource "aws_iam_role" "execution" {
  name                 = "${var.project}-app-execution"
  assume_role_policy   = data.aws_iam_policy_document.trust["execution"].json
  permissions_boundary = local.boundary_arn
}

data "aws_iam_policy_document" "execution" {
  statement {
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
    ]
    resources = [data.aws_ecr_repository.app.arn]
  }

  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.app.arn}:*"]
  }

  statement {
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [aws_secretsmanager_secret.db.arn]
  }
}

resource "aws_iam_role_policy" "execution" {
  name   = "execution"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.execution.json
}

# --- Task: call the models, read and write raw filings -----------------------

resource "aws_iam_role" "task" {
  name                 = "${var.project}-app-task"
  assume_role_policy   = data.aws_iam_policy_document.trust["task"].json
  permissions_boundary = local.boundary_arn
}

data "aws_iam_policy_document" "task" {
  # Only the three models in use. Haiku goes through a global inference profile, which
  # also needs access to the model itself in whichever region serves the request.
  statement {
    actions = [
      "bedrock:InvokeModel",
      "bedrock:InvokeModelWithResponseStream",
    ]
    resources = [
      "arn:aws:bedrock:${var.region}::foundation-model/amazon.titan-embed-text-v2:0",
      "arn:aws:bedrock:${var.region}::foundation-model/cohere.rerank-v3-5:0",
      "arn:aws:bedrock:*::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0",
      "arn:aws:bedrock:${var.region}:${local.account_id}:inference-profile/global.anthropic.claude-haiku-4-5-20251001-v1:0",
    ]
  }

  # Without ListBucket, a filing that is not there yet returns 403 instead of 404.
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.raw.arn]
  }

  statement {
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${aws_s3_bucket.raw.arn}/*"]
  }
}

resource "aws_iam_role_policy" "task" {
  name   = "task"
  role   = aws_iam_role.task.id
  policy = data.aws_iam_policy_document.task.json
}

# --- Scheduler: keep the database stopped while asleep -----------------------

resource "aws_iam_role" "scheduler" {
  name                 = "${var.project}-app-scheduler"
  assume_role_policy   = data.aws_iam_policy_document.trust["scheduler"].json
  permissions_boundary = local.boundary_arn
}

data "aws_iam_policy_document" "scheduler" {
  statement {
    actions   = ["rds:StopDBInstance"]
    resources = [aws_db_instance.main.arn]
  }
}

resource "aws_iam_role_policy" "scheduler" {
  name   = "scheduler"
  role   = aws_iam_role.scheduler.id
  policy = data.aws_iam_policy_document.scheduler.json
}
