# The python sandbox image: Python 3.12, pytest and the runner as the entrypoint.
# The tag is for readers; the digest pins the multi-arch base image.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY requirements.lock /tmp/requirements.lock
COPY runner.py /opt/redgreen/runner.py

# Every package is pinned by hash and installed from a wheel, without resolving anything.
# /tmp and /var/tmp become links into the tmpfs the sandbox mounts at /sandbox; the runner
# makes their targets. No file keeps a setuid or setgid bit.
RUN pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore \
        --require-hashes --no-deps --only-binary=:all: -r /tmp/requirements.lock \
    && python -m pip check \
    && groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin sandbox \
    && rm -rf /tmp /var/tmp \
    && ln -s /sandbox/tmp /tmp \
    && ln -s /sandbox/var-tmp /var/tmp \
    && mkdir -m 0755 /sandbox \
    && chown -R 0:0 /opt/redgreen \
    && chmod 0755 /opt/redgreen \
    && chmod 0644 /opt/redgreen/runner.py \
    && find / -xdev -type f -perm /6000 -exec chmod ug-s {} +

USER 10001:10001
ENTRYPOINT ["/usr/local/bin/python3", "-I", "-S", "/opt/redgreen/runner.py"]
