#!/usr/bin/env bash
# Start or stop the database and wait until it is done. Run by Terraform (database.tf).
# Safe to run again from any state, including halfway through a start or a stop.
#   DB=production-rag WANT=available|stopped bash db_state.sh
set -euo pipefail
export AWS_PAGER=""

asked=no # the status can lag behind the request for a few seconds
for _ in $(seq 120); do
  status=$(aws rds describe-db-instances --db-instance-identifier "$DB" \
    --query 'DBInstances[0].DBInstanceStatus' --output text)
  echo "Database is $status, want $WANT"

  case "$WANT:$status" in
    available:available | available:storage-optimization | stopped:stopped) exit 0 ;;
    *:*failed* | *:incompatible-* | *:inaccessible-*)
      echo "The database needs attention in the RDS console" >&2
      exit 1
      ;;
    available:stopped) action=start-db-instance ;;
    stopped:available) action=stop-db-instance ;;
    *) action="" ;; # starting, stopping, backing up: wait for it to finish
  esac

  if [ -n "$action" ] && [ "$asked" = no ]; then
    aws rds "$action" --db-instance-identifier "$DB" > /dev/null
    asked=yes
  fi
  sleep "${POLL_SECONDS:-15}"
done
echo "Gave up after 30 minutes" >&2
exit 1
