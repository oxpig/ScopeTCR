# Deploying the SCoPE<sup>TCR</sup> web interface

**Internal document.** The web interface is intended to be hosted centrally and
reached over a URL, not installed and run by each user. It is deliberately not
described in `README.md`, which covers the CLI and Python API only.

If this repository is ever made public, see [Before going public](#before-going-public)
at the end, because the files described here would travel with it.

---

## What the interface is

A Streamlit app (`app.py`) wrapping the same library the CLI uses. It offers
both modes, peptidome screening and scoring user-supplied candidates, exposes
every threshold in the sidebar, and lets the user download each region CSV.

It adds no scientific capability over the CLI. It exists so collaborators
without a terminal workflow can still run a screen.

---

## Running it with Docker (recommended)

The image bakes in the artifacts and pre-warms the UMAP refit at build time, so
the first screen a user runs is fast and the container needs no network.

```bash
docker build -t scopetcr .
docker run --rm --name scopetcr -p 8501:8501 scopetcr
```

The interface is then on <http://localhost:8501>.

`--name scopetcr` means a second start fails with a clear "name already in use"
rather than a confusing port error, and `--rm` stops dead containers piling up.
To replace a running instance:

```bash
docker rm -f scopetcr
```

If a stale container from an earlier session is holding the port:

```bash
docker rm -f $(docker ps -q --filter "publish=8501")
```

Closing the terminal does **not** stop the container. The Docker daemon owns its
lifecycle, so it keeps running until explicitly stopped.

### Hosting it persistently

For the group machine, use a restart policy and run detached so it survives
reboots and logouts:

```bash
docker run -d --restart unless-stopped --name scopetcr -p 8501:8501 scopetcr
```

Check it is healthy:

```bash
curl -f http://localhost:8501/_stcore/health   # prints "ok"
docker logs scopetcr
```

To update after a code change, rebuild and replace:

```bash
docker build -t scopetcr .
docker rm -f scopetcr
docker run -d --restart unless-stopped --name scopetcr -p 8501:8501 scopetcr
```

Streamlit binds to `0.0.0.0:8501` inside the container, so `-p 8501:8501`
exposes it on the host. Put it behind the group's reverse proxy or restrict the
port at the firewall rather than exposing 8501 to the open internet.

---

## Running it without Docker

Needs the optional `web` extra:

```bash
pip install -e ".[web]"
streamlit run app.py
```

Slower on first use, since the UMAP model refits from the training features
(~80s) and writes a ~130MB `artifacts/umap_refitted.pkl` cache. That file is
gitignored and regenerates on demand.

---

## Rebuild cost

`Dockerfile` does `COPY . .` before `pip install` and the UMAP pre-warm, so
**any** source change invalidates both and a rebuild costs roughly two minutes
even for a one-line edit. Copying `app.py` last would make interface-only
changes rebuild in seconds:

```dockerfile
COPY pyproject.toml README.md ./
COPY scopetcr/ ./scopetcr/
COPY artifacts/ ./artifacts/
RUN pip install --no-cache-dir ".[web]"
RUN python -c "...pre-warm..."
COPY app.py .
```

Not changed yet, since it alters the build and deserves a deliberate decision.

For iterating without rebuilding at all, mount the source over the image's,
leaving `/app/artifacts` intact so the baked UMAP cache is still used:

```bash
docker run --rm -p 8501:8501 \
  -v "$(pwd)/app.py:/app/app.py" \
  -v "$(pwd)/scopetcr:/app/scopetcr" \
  scopetcr
```

Streamlit reloads `app.py` on save. Changes under `scopetcr/` need a container
restart, but still no rebuild. Do **not** mount the whole repo as `-v "$(pwd):/app"`:
that shadows `/app/artifacts` with the local copy, which has no
`umap_refitted.pkl`, forcing an ~80s refit on every start.

---

## Testing the interface

`tests/test_app.py` runs the app headlessly through Streamlit's own test
harness, which catches any exception raised while the page renders:

```bash
pip install -e ".[web,dev]"
pytest tests/test_app.py -v
```

Without the `web` extra these tests skip rather than fail, so CI stays green on
a CLI-only install.

---

## Before going public

The repository is currently private. If it is published, these files ship with
it and anyone could stand up their own instance:

- `app.py`
- `Dockerfile`
- `.github/workflows/deploy-image.yml` (builds and pushes to ghcr.io)
- this file

Removing the documentation does not prevent it. If self-hosting should not be
possible, the options are to keep those files in a private repository and
publish only the `scopetcr` package, or to change the licence. The project is
currently **MIT**, which explicitly grants everyone the right to run, modify and
redistribute the interface.

Also confirm before publishing that the ghcr.io package visibility matches the
intent. It is private today.
