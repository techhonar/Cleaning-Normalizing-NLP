# Start from tiny Alpine Linux with Nginx pre-installed (fast to download, ~45 MB total).
FROM nginx:1.27-alpine

# Delete Nginx's default welcome config so only our custom nginx.conf is used.
RUN rm -f /etc/nginx/conf.d/default.conf

# Copy our Nginx rules (static file server + /api/ reverse proxy to backend).
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy the HTML, CSS, and JavaScript files into Nginx's web root folder.
COPY public /usr/share/nginx/html

# Nginx listens on standard HTTP port 80 inside the container.
EXPOSE 80

# Built-in health check using busybox wget.
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD wget -qO- http://127.0.0.1/healthz >/dev/null || exit 1
