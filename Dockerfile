FROM ubuntu:24.04

RUN apt update && apt install -y \
  build-essential \
  git \
  cmake \
  clinfo \
  ocl-icd-opencl-dev \
  opencl-headers \
  intel-opencl-icd

WORKDIR /workspace

CMD ["tail", "-f", "/dev/null"]