FROM node:24.11.0-alpine3.22 AS dependencies
WORKDIR /app
RUN corepack enable && corepack prepare pnpm@11.25.0 --activate
COPY trace-ui/package.json trace-ui/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

FROM node:24.11.0-alpine3.22 AS builder
WORKDIR /app
ENV TRACE_API_URL=http://trace-api:8091
RUN corepack enable && corepack prepare pnpm@11.25.0 --activate
COPY --from=dependencies /app/node_modules ./node_modules
COPY trace-ui/ ./
RUN pnpm build

FROM node:24.11.0-alpine3.22 AS runtime
ENV NODE_ENV=production \
    HOSTNAME=0.0.0.0 \
    PORT=3002 \
    TRACE_API_URL=http://trace-api:8091
WORKDIR /app
RUN addgroup --system --gid 1001 nodejs && adduser --system --uid 1001 nextjs
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static
USER nextjs
EXPOSE 3002
CMD ["node", "server.js"]
