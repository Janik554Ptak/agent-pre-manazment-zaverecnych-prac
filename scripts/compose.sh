set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
docker_context="${ZP_DOCKER_CONTEXT:-default}"

exec docker --context "$docker_context" compose --project-name zp-agent \
    --project-directory "$project_root/deployment" \
    --env-file "$project_root/.env" \
    -f "$project_root/deployment/docker-compose.yml" "$@"
