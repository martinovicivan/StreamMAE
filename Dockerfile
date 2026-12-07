# StreamMAE environment (pretraining, segmentation and depth evaluation).
#   docker build -t streammae .          (or: podman build -t streammae .)
# The code is mounted at run time. The image only holds the Python environment.
# How to run it: docs/INSTALL.md.
FROM docker.io/condaforge/miniforge3:24.11.3-2

ENV PYTHONNOUSERSITE=1 \
    PIP_NO_CACHE_DIR=1

RUN conda create -y -n streammae python=3.11 && conda clean -afy
ENV PATH=/opt/conda/envs/streammae/bin:$PATH

COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

WORKDIR /workspace
