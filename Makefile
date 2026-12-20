NVCC ?= nvcc
ARCH ?=
NVCCFLAGS ?= -O3 -std=c++14 -lineinfo
TARGET = matmul
SRC = src/main.cu src/matmul_naive.cu src/matmul_tiled.cu

.PHONY: all test clean
all: $(TARGET)
$(TARGET): $(SRC) include/matmul.h
	$(NVCC) $(NVCCFLAGS) $(ARCH) -Iinclude $(SRC) -o $@
test: $(TARGET)
	./$(TARGET) 1 8 3
	./$(TARGET) 31 16 3
	./$(TARGET) 65 32 3
	./$(TARGET) 128 16 3
clean:
	rm -f $(TARGET)
