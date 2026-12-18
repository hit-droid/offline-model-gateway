# omgw — offline model gateway image (zero third-party dependencies)
FROM python:3.12-slim

LABEL org.opencontainers.image.title="omgw" \
      org.opencontainers.image.description="Offline-first, OpenAI-compatible gateway for local LLMs" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY . /app

RUN useradd --create-home --uid 10001 omgw && chown -R omgw:omgw /app
USER omgw

EXPOSE 8787
ENTRYPOINT ["python", "-m", "omgw"]
CMD ["serve", "-c", "gateway.toml"]
