# Keep related trajectories together

A random split by frame can put nearly identical configurations on both sides of an evaluation. Trace 60 synthetic frames back to ten trajectories before assigning them.

[Download Python script](examples/source_split.py){ .md-button download }

## Set up

With MLIPTune 0.8.0, the script uses `mlip_tune.grouped_split` to recompute and check each assignment. With 0.7.0, it plots the saved assignments only.

```python
--8<-- "source_split.py:imports"
```

## Check both source identifiers

Trajectories 0 and 1 share an initial structure. The other trajectories start independently. Related identifiers connect transitively and the split requires at least three independent groups.

```python
--8<-- "source_split.py:compute"
```

## Color trajectories by assignment

```python
--8<-- "source_split.py:plot"
```

![Ten trajectories colored by training, development or independent evaluation assignment](examples/source_split.png){ .plot }

## Read the result

With seed 7 the split contains **41 training, 10 development and 9 evaluation frames**. Bars 0 and 1 must have the same color. Complete groups take priority over exact fractions.

To test `grouped_split`, give every record the same batch ID. The function should reject the single connected group. For real data preserve source IDs through [import](prepare.md) and [Run handoffs](run-handoffs.md) (see the [0.8.0 release notes](development.md)).
