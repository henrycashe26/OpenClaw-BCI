FROM python:3.14-slim

# Install system deps for BrainFlow native libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy package files first for better layer caching
COPY signal-processor/pyproject.toml /app/signal-processor/

# Install Python dependencies
RUN pip install --no-cache-dir -e /app/signal-processor

# Copy source code
COPY signal-processor/src /app/signal-processor/src

# Default to synthetic board mode (no hardware needed).
#
# SECURITY: BCI_HOST defaults to 127.0.0.1 (container-internal).
# To expose the API outside the container, run with
# `-e BCI_HOST=0.0.0.0` AND make sure the host network is trusted,
# OR put a reverse proxy with auth in front of the container.
# Brain state data is health-adjacent; see SECURITY.md for details.
ENV BCI_HOST=127.0.0.1
ENV BCI_PORT=7680

EXPOSE 7680

WORKDIR /app/signal-processor
CMD ["python", "-m", "src", "--synthetic"]
