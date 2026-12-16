# --- Password ----------------------------------------------------------------
# Generated once and stored only in Secrets Manager. Ephemeral values and write-only
# arguments are never saved in the plan or the state. The database reads the password
# back from the secret, so the two match even if an apply stops between them.
# To rotate: raise password_version, apply, then restart the service.

locals {
  password_version = 1
}

ephemeral "random_password" "db" {
  length  = 32
  special = false
}

resource "aws_secretsmanager_secret" "db" {
  name                    = "${var.project}/db-password"
  recovery_window_in_days = 0 # lets the stack be destroyed and recreated at once
}

resource "aws_secretsmanager_secret_version" "db" {
  secret_id                = aws_secretsmanager_secret.db.id
  secret_string_wo         = ephemeral.random_password.db.result
  secret_string_wo_version = local.password_version
}

ephemeral "aws_secretsmanager_secret_version" "db" {
  secret_id = aws_secretsmanager_secret_version.db.secret_id
}

# --- Postgres ----------------------------------------------------------------

resource "aws_db_subnet_group" "main" {
  name       = var.project
  subnet_ids = aws_subnet.private[*].id
}

resource "aws_db_instance" "main" {
  identifier     = var.project
  engine         = "postgres"
  engine_version = "17" # same major version as docker-compose.yml and CI
  instance_class = "db.t4g.micro"

  allocated_storage = 20
  storage_type      = "gp3"
  storage_encrypted = true

  db_name             = "rag"
  username            = "rag"
  password_wo         = ephemeral.aws_secretsmanager_secret_version.db.secret_string
  password_wo_version = local.password_version

  db_subnet_group_name   = aws_db_subnet_group.main.name
  vpc_security_group_ids = [aws_security_group.db.id]
  publicly_accessible    = false

  backup_retention_period  = 7
  engine_lifecycle_support = "open-source-rds-extended-support-disabled"
  apply_immediately        = true

  # The index is rebuilt from the filings by the ingest job, so no final snapshot.
  # Destroying the database does lose the query log.
  skip_final_snapshot = true
}

# --- Sleep -------------------------------------------------------------------

# Not aws_rds_instance_state: it waits for the database to be available before it
# starts it, so it can stop a database but never start one (AWS provider 6.75).
# Needs the AWS CLI and bash where Terraform runs.
resource "terraform_data" "db_state" {
  triggers_replace = [aws_db_instance.main.id, var.awake]

  provisioner "local-exec" {
    command = "bash ${path.module}/db_state.sh"
    environment = {
      AWS_REGION = var.region
      DB         = aws_db_instance.main.identifier
      WANT       = var.awake ? "available" : "stopped"
    }
  }
}

# RDS starts a stopped instance again after 7 days. While the stack sleeps, this
# stops it daily. Stopping an instance that is already stopped fails harmlessly.
resource "aws_scheduler_schedule" "keep_db_stopped" {
  name                = "${var.project}-keep-db-stopped"
  description         = "While asleep, stop the database if RDS has restarted it"
  schedule_expression = "cron(0 7 * * ? *)"
  state               = var.awake ? "DISABLED" : "ENABLED"

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = "arn:aws:scheduler:::aws-sdk:rds:stopDBInstance"
    role_arn = aws_iam_role.scheduler.arn
    input    = jsonencode({ DbInstanceIdentifier = aws_db_instance.main.identifier })

    retry_policy {
      maximum_retry_attempts = 0
    }
  }
}
