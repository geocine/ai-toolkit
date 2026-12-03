# ---- ui-go: appended to upstream's /start.sh in place of its UI launch ----
# One program per mode, never both:
#   standalone        upstream's own app, started by upstream's own step
#                     (/start-upstream-ui.sh): its Next.js UI, API and job
#                     worker. No Go server, no studio, no /mcp.
#   worker, studio    the Go server alone (it runs the job queue itself).
#                     Upstream's Next.js UI and worker never start.
# Upstream relies on compose mounting these; a bare `docker run` has none, and
# dataset create (a non-recursive mkdir, like upstream) would fail without them.
mkdir -p /app/ai-toolkit/datasets /app/ai-toolkit/output /app/ai-toolkit/data
# the mode as the Go server reads it: trimmed, any case
aitk_mode=$(printf '%s' "${AITK_MODE:-worker}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')
if [ "$aitk_mode" = "standalone" ]; then
    exec bash /start-upstream-ui.sh
fi
echo "Starting AI Toolkit (Go server, ${aitk_mode})..."
# The schema belongs to upstream (ui/prisma/schema.prisma). Bring the database
# (possibly a mounted one from an older release) up to date before serving.
cd /app/ai-toolkit/ui && npx prisma db push --skip-generate
cd /app/ai-toolkit/ui-go && exec ./aitk-server --port 8675 2>&1
