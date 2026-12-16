output "deploy_role_arn" {
  description = "Set as the AWS_ROLE_ARN secret of the prod GitHub environment."
  value       = aws_iam_role.deploy.arn
}

output "eval_role_arn" {
  description = "Set as the AWS_ROLE_ARN secret of the eval GitHub environment."
  value       = aws_iam_role.eval.arn
}

output "state_bucket" {
  value = aws_s3_bucket.state.bucket
}

output "ecr_repository_url" {
  value = aws_ecr_repository.app.repository_url
}

output "app_permissions_boundary_arn" {
  description = "infra/ must set this on every role it creates."
  value       = aws_iam_policy.app_boundary.arn
}

output "github_subject" {
  description = "The only OIDC subject that may assume the deploy role."
  value       = local.github_subject
}
