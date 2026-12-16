# --- Gelistirme hedefi (docker-compose.dev.yml) -----------------------------
FROM node:24-alpine AS dev
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ ./
EXPOSE 5173
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]

# --- Uretim derlemesi -------------------------------------------------------
FROM node:24-alpine AS build
WORKDIR /app
ARG VITE_API_BASE_URL=/api
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# --- nginx ile servis -------------------------------------------------------
# Yapilandirma sablonlardan uretilir (infra/nginx/templates): acilista yalnizca
# AKORT_* degiskenleri yerine konur; nginx'in kendi $degiskenlerine dokunulmaz.
# HTTP ya da HTTPS kipi AKORT_TLS ile secilir (infra/docker-compose.tls.yml).
FROM nginx:1.30-alpine AS runtime
ENV NGINX_ENVSUBST_FILTER=^AKORT_
COPY infra/nginx/templates/ /etc/nginx/templates/
COPY infra/nginx/tls/tls-servers.conf /etc/nginx/akort-tls/tls-servers.conf
COPY --chmod=755 infra/nginx/entrypoint.d/ /docker-entrypoint.d/
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80 443 9443
# TLS kipinde 80 yalnizca yonlendirir; saglik ucu iki kipte de HTTP'dedir.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD wget -qO- http://127.0.0.1/nginx-health >/dev/null 2>&1 || exit 1

# Kaynak commit'i (scripts/git_revision.sh).
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.title="akort-web" \
      org.opencontainers.image.revision="${GIT_REVISION}"

CMD ["nginx", "-g", "daemon off;"]
