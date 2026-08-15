FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY gateway ./gateway

RUN pip install --no-cache-dir .

# State: config.json (API key hash), signing_secret, sessions.json.
ENV GATEWAY_STATE_DIR=/state
VOLUME ["/state"]

EXPOSE 8100

CMD ["deeptutor-gateway", "serve", "--host", "0.0.0.0", "--port", "8100"]
