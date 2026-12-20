FROM ubuntu:22.04
RUN apt-get update -qq && apt-get install -y -qq python3 python3-pip libgl1 libglib2.0-0 graphviz >/dev/null && rm -rf /var/lib/apt/lists/*
COPY onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl /tmp/
RUN pip3 install -q numpy==1.23.0 protobuf==3.20.3 onnx==1.14.0 opencv-python-headless==4.8.1.78 /tmp/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
ENV TIDL_TOOLS_PATH=/tidl_tools LD_LIBRARY_PATH=/tidl_tools
