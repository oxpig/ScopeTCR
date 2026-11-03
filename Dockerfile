FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY . .

RUN pip install --no-cache-dir ".[web]"

# Streamlit's index.html hard-references ./favicon.png from its static dir, so
# replace that file directly. page_icon alone is applied client-side after the
# websocket connects and does not control the first paint.
RUN cp /app/assets/icon3.png \
    "$(python -c 'import os, streamlit; print(os.path.dirname(streamlit.__file__))')/static/favicon.png"

ENV NUMBA_NUM_THREADS=1
ENV SCOPETCR_ARTIFACTS_DIR=/app/artifacts

# Pre-warm UMAP refit and Numba JIT at build time so first inference is fast
RUN python -c "\
import os, numpy as np; \
os.environ['NUMBA_NUM_THREADS'] = '1'; \
from scopetcr.artifacts import load_umap; \
from pathlib import Path; \
print('Pre-warming UMAP and Numba JIT...'); \
m = load_umap(Path('/app/artifacts')); \
m.transform(np.zeros((1, 36), dtype=np.float32)); \
print('Pre-warm complete.'); \
"

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
