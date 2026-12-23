SRC = main.c engine.c sample.c model.c forward.c kernels.c kernels_avx2.c quant.c gguf.c pool.c draft.c gpuglue.c dspglue.c lora.c
NDK ?= $(HOME)/Android/Sdk/ndk/30.0.16248370
ACC = $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang
all: nord-host nord-android
nord-host: $(SRC) nord.h tables.h draft.h sample.h nord_api.h
	gcc -O3 -march=native -g -Wall -Wno-unused-function -o $@.tmp $(SRC) -lm -lpthread && mv -f $@.tmp $@   # rename: never overwrite a running binary in place
nord-android: $(SRC) nord.h tables.h draft.h sample.h nord_api.h
	$(ACC) -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-a55 -Wall -Wno-unused-function -DNORD_GPU -I../gpu/third_party/OpenCL-Headers -Wno-deprecated-declarations -o $@.tmp $(SRC) ../gpuoff/gpuoff.c -ldl -lm && mv -f $@.tmp $@   # rename, as nord-host

requant: tools/requant.c gguf.c quant.c nord.h
	gcc -O3 -march=native -fopenmp -Wall -o $@ tools/requant.c gguf.c quant.c -lm

test: tests/sample_test.c sample.c sample.h tests/kernels_test.c kernels.c kernels_avx2.c
	gcc -O2 -Wall -o tests/sample_test tests/sample_test.c sample.c -lm && ./tests/sample_test
	gcc -O2 -march=native -Wno-unused-function -o tests/kernels_test tests/kernels_test.c kernels_avx2.c quant.c gguf.c -lm && ./tests/kernels_test
