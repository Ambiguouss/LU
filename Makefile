FLAGS = -std=c++17 -O3 -march=native -Wall -Wextra -Wshadow

all: bin/test bin/bench bin/bench_plain

bin:
	mkdir -p bin

bin/test: test.cpp LU.cpp | bin
	g++ $(FLAGS) -fopenmp test.cpp -o $@

bin/bench: bench.cpp LU.cpp | bin
	g++ $(FLAGS) -fopenmp bench.cpp -o $@

# no OpenMP: the baseline
bin/bench_plain: bench.cpp LU.cpp | bin
	g++ $(FLAGS) -Wno-unknown-pragmas bench.cpp -o $@

test: bin/test
	./bin/test

# pauses let the laptop cool down
results: bin/bench bin/bench_plain
	mkdir -p results
	./bin/bench_plain 2>/dev/null > results/plain.csv
	for t in 1 2 4 8; do \
		sleep 20; \
		OMP_NUM_THREADS=$$t ./bin/bench 2>/dev/null > results/omp_$$t.csv; \
	done

clean:
	rm -rf bin

.PHONY: all test results clean