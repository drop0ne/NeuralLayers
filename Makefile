CC ?= cc
CXX ?= c++
PYTHON ?= python3
CFLAGS ?= -O2
CXXFLAGS ?= -O2
WARN = -Wall -Wextra -Wconversion -Wpedantic -Werror
SAN = -O1 -g -fno-omit-frame-pointer -no-pie -fsanitize=address,undefined
PROGRAMS = build/test_c build/test_cpp
INSTRUMENTED = build/sanitize/test_c build/sanitize/test_cpp

.PHONY: all test check bench benchmark sanitize clean
all: $(PROGRAMS)

build build/sanitize:
	mkdir -p $@

build/test_c build/sanitize/test_c: tests/test_c.c c/neurallayers.c c/neurallayers.h
	$(CC) -std=c11 $(CPPFLAGS) $(CFLAGS) $(WARN) -Ic tests/test_c.c c/neurallayers.c $(LDFLAGS) -lm -o $@

build/test_cpp build/sanitize/test_cpp: tests/test_cpp.cpp cpp/neurallayers.hpp
	$(CXX) -std=c++17 $(CPPFLAGS) $(CXXFLAGS) $(WARN) -Icpp tests/test_cpp.cpp $(LDFLAGS) -o $@

$(PROGRAMS): | build
$(INSTRUMENTED): | build/sanitize
$(INSTRUMENTED): override CFLAGS = $(SAN)
$(INSTRUMENTED): override CXXFLAGS = $(SAN)

test: check sanitize
check: bench
	$(PYTHON) -B tests/test.py $(PROGRAMS)

bench benchmark: all
	build/test_c --bench
	build/test_cpp --bench
	$(PYTHON) -B tests/test.py --bench

sanitize: export ASAN_OPTIONS = detect_leaks=0:halt_on_error=1
sanitize: export UBSAN_OPTIONS = halt_on_error=1
sanitize: $(INSTRUMENTED)
	build/sanitize/test_c --bench
	build/sanitize/test_cpp --bench
	$(PYTHON) -B tests/test.py $(INSTRUMENTED)

clean:
	rm -rf build
