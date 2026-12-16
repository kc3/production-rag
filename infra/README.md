# Infrastructure

Terraform for one AWS account, in two stacks that share a state bucket.

| Stack | Holds | Applied by |
| --- | --- | --- |
| `bootstrap/` | State bucket, ECR repository, monthly budget, eval role, deploy role and its permissions boundary | An administrator, by hand, rarely |
| `.` (this folder) | Network, load balancer, ECS service, database, secrets | `.github/workflows/deploy.yml`, as the deploy role |

The split exists because a deploy needs the state bucket, the role and the image
repository before it can run, and because the deploy role must not be able to
change its own permissions.

## Application stack

```mermaid
flowchart LR
  V[Visitor] -->|HTTPS| CF[CloudFront]
  CF -->|page| S3S[(S3: site)]
  CF -->|/v1/*, /readyz| ALB[Load balancer]
  subgraph VPC
    ALB --> T[Fargate task<br/>migrate, then api]
    T --> DB[(RDS Postgres<br/>pgvector)]
  end
  T --> BR[Bedrock]
  T --> S3R[(S3: raw filings)]
  SM[Secrets Manager] -.->|password| T
  EB[Scheduler] -.->|keeps stopped<br/>while asleep| DB
```

| File | Holds |
| --- | --- |
| `network.tf` | VPC, public and private subnets, security groups |
| `database.tf`, `db_state.sh` | Password, Postgres 17, starting and stopping it, the sleep schedule |
| `service.tf` | Task definition, load balancer, ECS service, logs |
| `cdn.tf` | CloudFront: one HTTPS address for the page and the API |
| `storage.tf` | Buckets for raw filings and the demo page |
| `iam.tf` | Roles for starting tasks, running the app and the schedule |

### Deploying

Run the `deploy` workflow from `main`. It needs a green CI run on the commit and an
approval in the `prod` environment. It builds an ARM image tagged with the commit SHA,
applies this folder, publishes `site/` and checks the live address. The first run takes
longest, because it creates the database and the CDN.

A new database is empty. Load the filings once, and again after changing the corpus or
the chunking. This runs the ingest steps as a task inside the VPC and prints its log:

```bash
SEC_CONTACT="Your Name you@example.com" make ingest
```

### Sleep and wake

`make sleep` and `make wake` do this locally with administrator credentials; the
`deploy` workflow does the same through its `awake` option. `make status` shows the
address and the state.


`awake = false` deletes the load balancer and the service and stops the database. The
URL, the page, the data and the index stay.

| | Awake | Asleep |
| --- | --- | --- |
| Fargate, 0.5 vCPU and 1 GB, ARM | $14 | — |
| Load balancer | $16–22 | — |
| Public IPv4 addresses (3) | $11 | — |
| RDS `db.t4g.micro` | $12 | — |
| Database storage, secret, images, logs | $3 | $3 |
| **Approximate total per month** | **$56–62** | **$3** |

Prices are for us-east-1 and exclude Bedrock, about $0.0035 per uncached question.

### Tracking cost

Every resource in both stacks is tagged `project = production-rag`, and the service
passes the tag on to its tasks. One-off tasks need `--propagate-tags TASK_DEFINITION`.
`project` must be active as a cost allocation tag in the account.

| What | Where to see it |
| --- | --- |
| Infrastructure | Cost Explorer, tag `project` |
| Bedrock | Cost Explorer, tag `iamPrincipal/project`: the tag on the role that calls the models. It can be activated only after the first call |
| Cost of one question | `cost_usd` in `query_log`, an estimate from token counts |

The budget `production-rag-monthly` covers the infrastructure row: $30, with emails at
50%, 80% and 100% of actual spend and at 100% of forecast spend.

### Checking a change

Needs Terraform 1.11 or later, and the AWS CLI to apply. This only plans:

```bash
terraform -chdir=infra init -backend-config="bucket=$STATE_BUCKET"
terraform -chdir=infra plan -var image_tag=$(git rev-parse HEAD)
```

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

The `eval` workflow runs code from open pull requests, so it has a role of its own,
`production-rag-eval`, for the `eval` environment only. It can call the four models it
needs and read the stored filings, nothing else. Its ARN is the `AWS_ROLE_ARN` secret of
that environment.

## Bootstrap

Needs Terraform 1.11 or later and administrator credentials in the environment.

```bash
export AWS_PROFILE=rag-admin AWS_REGION=us-east-1
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
STATE_BUCKET=production-rag-tfstate-$ACCOUNT_ID

aws s3api create-bucket --bucket $STATE_BUCKET
terraform -chdir=infra/bootstrap init -backend-config="bucket=$STATE_BUCKET"
terraform -chdir=infra/bootstrap import aws_s3_bucket.state $STATE_BUCKET
echo 'alert_email = "you@example.com"' > infra/bootstrap/terraform.tfvars
terraform -chdir=infra/bootstrap apply
terraform -chdir=infra/bootstrap output -raw deploy_role_arn | gh secret set AWS_ROLE_ARN --env prod
terraform -chdir=infra/bootstrap output -raw eval_role_arn | gh secret set AWS_ROLE_ARN --env eval
```

The bucket is created first because it stores this stack's own state. A role ARN is
not a credential, but it contains the account ID and this repository's workflow logs
are public, so each is stored as a secret of its environment, which GitHub masks.

GitHub's OIDC provider must already exist. An account can hold only one, shared by
every repository that deploys to it, so this stack looks it up and does not manage
it. To create it in a new account:

```bash
aws iam create-open-id-connect-provider \
  --url https://token.actions.githubusercontent.com \
  --client-id-list sts.amazonaws.com
```
