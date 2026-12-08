F ?= test/unit/test_smoke.jl
NP ?= 2

.PHONY: image bootstrap check-env shell test test-unit test-cred test-one test-mpi clean-depot

image:
	./scripts/typhoon image

bootstrap:
	./scripts/typhoon bootstrap

check-env:
	./scripts/typhoon check-env

shell:
	./scripts/typhoon shell

test:
	./scripts/typhoon test

test-unit:
	./scripts/typhoon test-unit

test-cred:
	./scripts/typhoon test-cred

test-one:
	./scripts/typhoon test-one "$(F)"

test-mpi:
	./scripts/typhoon test-mpi "$(NP)" "$(F)"

clean-depot:
	./scripts/typhoon clean-depot
