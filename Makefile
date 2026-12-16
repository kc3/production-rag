# Operating the AWS stack. Needs admin credentials in the environment
# (AWS_PROFILE=rag-admin, AWS_REGION=us-east-1) and `terraform -chdir=infra init`,
# see infra/README.md. Deploying new code is .github/workflows/deploy.yml.

TF := terraform -chdir=infra

.PHONY: help status sleep wake ingest

help: ## List the targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

status: ## Address, version, and whether the API is awake
	@$(TF) output url && $(TF) output awake && $(TF) output image_tag

sleep: ## Remove the load balancer and service, stop the database (~$3 a month)
	$(TF) apply -var awake=false -var image_tag=$$($(TF) output -raw image_tag)

wake: ## Bring the API back at the same version (~$2 a day)
	$(TF) apply -var awake=true -var image_tag=$$($(TF) output -raw image_tag)

ingest: ## Load the filings into the AWS database (needs SEC_CONTACT)
	uv run python scripts/aws_ingest.py
