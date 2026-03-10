NVCC = nvcc
TARGET = bin/gpu_filter

SRC = src/main.cu

all:
	$(NVCC) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)