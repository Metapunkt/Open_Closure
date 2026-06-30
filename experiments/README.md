# Open Closure Experiments

This folder contains the historical and diagnostic experiments that led from the original
Artrhythmetic Neural Attention research line to the current Open Closure framing.

The experiments are part of the audit trail. They should not be read as a single clean benchmark
suite proving a novel architecture. The current public claim is narrower: Open Closure provides
usable closure construction, faithful role-masked routing over trusted closures, and audit traces for
what was used or ignored.

## Boundary

Experiments in this folder may create:

- toy models
- small scripts
- local JSON fixtures
- generated reports
- diagrams
- pseudocode

Experiments in this folder must not modify:

- Synesyn runtime code
- Artrhythmetic Store implementation files
- Godot scenes or scripts
- Hub API routes
- production tests
- canonical project data outside this folder

## Historical Experiment Areas

```text
coin_toss/
  Validate outcome axis plus meta-state axes.

odu_cast/
  Validate binary mark structure plus complementarity and recursion axes.

memory_retrieval/
  Validate selected, rejected, and latent retrieval decisions without importing production code.
```

## Validation Rule

Every experiment should answer:

```text
Does each new dimension carry a named kind of information, change a computable operation, and leave a trace?
```

If an axis or value does not pass that test, it should be removed or merged into an existing axis.
