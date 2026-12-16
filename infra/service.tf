resource "aws_cloudwatch_log_group" "app" {
  name              = "/${var.project}/app"
  retention_in_days = 14
}

resource "aws_ecs_cluster" "main" {
  name = var.project
}

locals {
  container = {
    image = "${data.aws_ecr_repository.app.repository_url}:${var.image_tag}"

    # libpq fills an empty URL from the PG* variables, so the password is never part
    # of a connection string.
    environment = [
      for name, value in {
        DATABASE_URL       = "postgresql://"
        PGHOST             = aws_db_instance.main.address
        PGPORT             = tostring(aws_db_instance.main.port)
        PGDATABASE         = aws_db_instance.main.db_name
        PGUSER             = aws_db_instance.main.username
        PGSSLMODE          = "require"
        AWS_DEFAULT_REGION = var.region # boto3 does not read AWS_REGION
        RAG_RAW_STORE      = "s3://${aws_s3_bucket.raw.bucket}/raw"
        LOG_FORMAT         = "json"

        # The demo is open, so these limits replace an API key.
        RAG_DAILY_LIMIT      = tostring(var.daily_question_limit)
        RAG_RATE_LIMIT       = "10" # per visitor and minute
        RAG_CLIENT_IP_HEADER = "CloudFront-Viewer-Address"
      } : { name = name, value = value }
    ]

    secrets = [{
      name      = "PGPASSWORD"
      valueFrom = aws_secretsmanager_secret.db.arn
    }]
  }
}

# `migrate` runs to completion before `api` starts: the API needs the vector extension
# that the first migration creates. One-off jobs such as ingest use the same task
# definition with the command of `api` overridden.
resource "aws_ecs_task_definition" "api" {
  family                   = "${var.project}-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "ARM64"
  }

  container_definitions = jsonencode([
    for name, extra in {
      migrate = {
        essential    = false
        command      = ["python", "-m", "alembic", "upgrade", "head"]
        portMappings = []
        dependsOn    = []
      }
      api = {
        essential    = true
        command      = ["uvicorn", "rag_app.api.main:app", "--host", "0.0.0.0", "--port", tostring(local.api_port)]
        portMappings = [{ containerPort = local.api_port, hostPort = local.api_port, protocol = "tcp" }]
        dependsOn    = [{ containerName = "migrate", condition = "SUCCESS" }]
      }
      } : merge(local.container, extra, {
        name = name
        logConfiguration = {
          logDriver = "awslogs"
          options = {
            awslogs-group         = aws_cloudwatch_log_group.app.name
            awslogs-region        = var.region
            awslogs-stream-prefix = "ecs"
          }
        }
    })
  ])

  # A new task must not start before its roles can read the secret and the image.
  depends_on = [aws_iam_role_policy.execution, aws_iam_role_policy.task]
}

# --- Only while awake --------------------------------------------------------
# An idle load balancer and its addresses cost more than the sleeping rest of the
# stack, so sleeping removes them instead of only scaling the service to zero.

resource "aws_lb" "main" {
  count              = var.awake ? 1 : 0
  name               = var.project
  load_balancer_type = "application"
  subnets            = aws_subnet.public[*].id
  security_groups    = [aws_security_group.alb.id]
  idle_timeout       = 120 # streamed answers

  depends_on = [aws_internet_gateway.main]
}

resource "aws_lb_target_group" "api" {
  count                = var.awake ? 1 : 0
  name                 = "${var.project}-api"
  vpc_id               = aws_vpc.main.id
  target_type          = "ip"
  port                 = local.api_port
  protocol             = "HTTP"
  deregistration_delay = 30

  health_check {
    path                = "/readyz"
    matcher             = "200"
    interval            = 15
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 4
  }
}

resource "aws_lb_listener" "http" {
  count             = var.awake ? 1 : 0
  load_balancer_arn = aws_lb.main[0].arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api[0].arn
  }
}

resource "aws_ecs_service" "api" {
  count           = var.awake ? 1 : 0
  name            = "${var.project}-api"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.api.arn
  launch_type     = "FARGATE"
  desired_count   = 1         # the rate limiter counts in process memory
  propagate_tags  = "SERVICE" # Fargate bills the task, which is otherwise untagged

  health_check_grace_period_seconds = 120
  wait_for_steady_state             = true

  network_configuration {
    subnets          = aws_subnet.public[*].id
    security_groups  = [aws_security_group.api.id]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api[0].arn
    container_name   = "api"
    container_port   = local.api_port
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  depends_on = [
    aws_lb_listener.http,
    aws_rds_instance_state.main,
    aws_route_table_association.public,
    aws_vpc_security_group_egress_rule.api_to_anywhere,
    aws_vpc_security_group_ingress_rule.db_from_api,
  ]
}
