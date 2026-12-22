FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m pip install --no-cache-dir jax==0.10.2 jaxlib==0.10.2 numpy==2.2.6 scipy==1.15.3 \
    && useradd --create-home --uid 1000 player
WORKDIR /app
COPY runtime/ /opt/bench/
COPY --chmod=600 feedback/ /opt/bench/references/
COPY starter.py MODEL.md /app/
RUN chmod 700 /opt/bench/references && chmod 755 /opt/bench/bench \
    && ln -s /opt/bench/bench /usr/local/bin/bench \
    && ln -s /opt/bench/cases /app/cases && chown player:player /app
ENTRYPOINT ["/bin/sh", "-c", "python -I /opt/bench/grade.py serve & exec \"$@\"", "--"]
CMD ["sleep", "infinity"]
