# Rustata glossary

## Relationships

- A **replication corpus** contains one or more **replication bundles**, and each bundle exposes one or more **replication workflows**.
- A replication workflow may require **Stata dependency packages** and **data inputs**; their identities, licenses, and access conditions remain distinct from those of the replication bundle.
- The **workflow denominator** is selected from replication workflows before results are observed.

## Replication corpus

A curated research set used to measure Rustata against real replication work without selecting projects based on observed Rustata results.

## Replication bundle

The scripts, documentation, and available data associated with reproducing a research paper's results.

*Avoid:* package, Stata package

## Replication workflow

One identified entrypoint and its declared inputs, dependencies, and expected observables within a replication bundle.

## Workflow denominator

The fixed set of replication workflow identities against which completion and blocker rates are measured.

## Stata dependency package

An add-on ado or Mata package that a replication workflow invokes in addition to Stata's built-in commands.

*Avoid:* package when the distinction from a replication bundle is not explicit

## Data input

A dataset or other source material required by a replication workflow, whose availability and access conditions are tracked independently from the workflow's code.

## Bundle license

The rights statement governing a replication bundle's code or documentation, distinct from data-access conditions and licenses of Stata dependency packages.

## Source access terms

The conditions governing how a replication bundle or data input may be obtained, distinct from the license governing later use or redistribution.

## Golden

A saved copy of what StataNow/SE 19.5 on Linux produced for one test, in `tests/differential/golden/`. The offline tests compare Rustata with it. A golden is always recorded by running Stata, never written by hand.

## Pending golden

A test whose golden hasn't been recorded yet, listed by name in `tests/differential/pending_goldens.txt`. The test runs in Rustata, but its results aren't compared with Stata. The list is empty on `master`.

## Flagged ambiguities

- "Package" previously referred both to a research replication bundle and to an add-on Stata dependency; use the distinct terms above.
- "License" may refer to a bundle license, a data input's access conditions, a Stata dependency package's license, or the Stata application license; name the layer explicitly.
