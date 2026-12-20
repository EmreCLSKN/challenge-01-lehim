ORT_INC := /usr/include/onnxruntime/include/onnxruntime/core
SRCS := main.cpp detector.cpp fusion.cpp voxel_map.cpp mavlink_pose.cpp http_server.cpp vo.cpp
OBJS := $(SRCS:.cpp=.o)
TARGET := merlin_stereo

PKG_CFLAGS := $(shell pkg-config --cflags gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 opencv4)
PKG_LIBS := $(shell pkg-config --libs gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 opencv4)

CXXFLAGS := -O3 -mcpu=cortex-a53 -std=c++17 -Wall -Wextra -pthread \
	-I$(ORT_INC)/session -I$(ORT_INC)/providers/tidl $(PKG_CFLAGS)

LDFLAGS := -pthread $(PKG_LIBS) \
	-lonnxruntime -lyaml-cpp -lvx_tidl_rt -ledgeai-apps-utils -ltivision_apps

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) -o $@

%.o: %.cpp common.hpp detector.hpp fusion.hpp voxel_map.hpp mavlink_pose.hpp http_server.hpp vo.hpp konum.hpp ../takip/iz.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)
