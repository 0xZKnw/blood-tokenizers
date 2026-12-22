BLOOD ?= $(HOME)/.blood/bin/blood

.PHONY: all check test test-debug lint demo clean

all: check test

check:
	$(BLOOD) check tokenizers examples

test:
	$(BLOOD) test tokenizers --release

test-debug:
	$(BLOOD) test tokenizers

lint:
	$(BLOOD) lint tokenizers examples

demo:
	$(BLOOD) build examples -o tokenizers_demo
	./tokenizers_demo

clean:
	rm -rf .blood tokenizers/.blood examples/.blood target tokenizers_demo
