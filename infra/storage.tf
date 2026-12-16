# raw: 10-K filings as downloaded, read by the chunking step.
# site: the static demo page, served by CloudFront even while the API sleeps.

resource "aws_s3_bucket" "raw" {
  bucket        = "${var.project}-raw-${local.account_id}"
  force_destroy = true # can be downloaded again and checked against data/corpus.yaml
}

resource "aws_s3_bucket" "site" {
  bucket        = "${var.project}-site-${local.account_id}"
  force_destroy = true # published from the repository
}

resource "aws_s3_bucket_public_access_block" "private" {
  for_each = {
    raw  = aws_s3_bucket.raw.id
    site = aws_s3_bucket.site.id
  }

  bucket                  = each.value
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

data "aws_iam_policy_document" "site" {
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.site.arn}/*"]

    principals {
      type        = "Service"
      identifiers = ["cloudfront.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "AWS:SourceArn"
      values   = [aws_cloudfront_distribution.main.arn]
    }
  }
}

resource "aws_s3_bucket_policy" "site" {
  bucket = aws_s3_bucket.site.id
  policy = data.aws_iam_policy_document.site.json
}
