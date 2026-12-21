FROM dolfinx/dolfinx:stable

# PyTorch with GPU support (default), or with --build-arg TORCH=cpu the smaller CPU-only build
ARG TORCH=gpu
RUN case "$TORCH" in \
      gpu) pip install torch ;; \
      cpu) pip install torch --index-url https://download.pytorch.org/whl/cpu ;; \
      *) echo "TORCH must be gpu or cpu, got '$TORCH'" >&2; exit 1 ;; \
    esac \
 && pip install emcee scikit-learn pandas ipykernel nbconvert
