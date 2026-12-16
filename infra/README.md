# Infrastructure

Terraform for one AWS account, in two stacks that share a state bucket.

| Stack | Holds | Applied by |
| --- | --- | --- |
| `bootstrap/` | State bucket, ECR repository, deploy role and its permissions boundary | An administrator, by hand, rarely |
| `.` (this folder) | Network, load balancer, ECS service, database, secrets, budget | `.github/workflows/deploy.yml`, as the deploy role |

The split exists because a deploy needs the state bucket, the role and the image
repository before it can run, and because the deploy role must not be able to
change its own permissions.

## Access

GitHub Actions gets short-lived credentials through OIDC; no AWS keys are stored in
GitHub. The trust policy matches one exact subject:

```
repo:kc3@3487529/production-rag@1451708407:environment:prod
```

The numbers are the owner and repository IDs. GitHub puts them in the subject for
repositories created after 15 July 2026, so the older `repo:kc3/production-rag:...`
form does not match. `gh api repos/kc3/production-rag/actions/oidc/customization/sub`
shows the prefix in use.

The deploy role can create IAM roles only if they are named `production-rag-app-*`
and carry the `production-rag-app-boundary` permissions boundary.

## Bootstrap

Needs Terraform 1.10 or later and administrator credentials in the environment.

```bash
export AWS_PROFILE=rag-admin AWS_REGION=us-east-1
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
STATE_BUCKET=production-rag-tfstate-$ACCOUNT_ID

aws s3api create-bucket --bucket $STATE_BUCKET
terraform -chdir=infra/bootstrap init -backend-config="bucket=$STATE_BUCKET"
terraform -chdir=infra/bootstrap import aws_s3_bucket.state $STATE_BUCKET
terraform -chdir=infra/bootstrap apply
terraform -chdir=infra/bootstrap output -raw deploy_role_arn | gh secret set AWS_ROLE_ARN --env prod
```

The bucket is created first because it stores this stack's own state. The role ARN is
not a credential, but it contains the account ID and this repository's workflow logs
are public, so it is stored as a secret of the `prod` environment, which GitHub masks.

GitHub's OIDC provider must already exist. An account can hold only one, shared by
every repository that deploys to it, so this stack looks it up and does not manage
it. To create it in a new account:

```bash
aws iam create-open-id-connect-provider \
  --url https://token.actions.githubusercontent.com \
  --client-id-list sts.amazonaws.com
```
