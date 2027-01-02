CC      := gcc
CFLAGS  := -std=c99 -O2 -Wall -Wextra -Werror -pedantic
LDFLAGS := -lm

all: seamos_selftest

seamos_selftest: seamos_kernel.c seamos_selftest.c seamos_kernel.h
	$(CC) $(CFLAGS) seamos_kernel.c seamos_selftest.c -o seamos_selftest $(LDFLAGS)

test: seamos_selftest
	./seamos_selftest

clean:
	rm -f seamos_selftest
