output "url" {
  value = "https://${aws_cloudfront_distribution.main.domain_name}"
}

output "awake" {
  value = var.awake
}

output "image_tag" {
  description = "Pass this back when sleeping or waking, so the version does not change."
  value       = var.image_tag
}

output "distribution_id" {
  value = aws_cloudfront_distribution.main.id
}

output "site_bucket" {
  value = aws_s3_bucket.site.bucket
}

# Inputs for `aws ecs run-task`, used by the ingest job.
output "run_task" {
  value = {
    cluster         = aws_ecs_cluster.main.name
    task_definition = aws_ecs_task_definition.api.family
    subnets         = aws_subnet.public[*].id
    security_group  = aws_security_group.api.id
    log_group       = aws_cloudwatch_log_group.app.name
  }
}
