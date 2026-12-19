# Check ASE forces against energy changes

Move one Si atom along x and compare the force returned by ASE with the negative slope of the energy curve. The built-in periodic replay runs on a CPU without model weights.

[Download Python script](examples/force_scan.py){ .md-button download }

## Set up

Install [MLIPTune](index.md) with Python 3.11 or newer. The temporary directory holds a fresh synthetic project and is removed after the scan.

```python
--8<-- "force_scan.py:imports"
```

## Displace atom 2

The replay accepts its own demonstration plan. Review a real plan manually. Use a development geometry and leave the independent evaluation set closed. The synthetic energy is quadratic in x, so the interval slope can be compared to the mean of the two endpoint forces.

```python
--8<-- "force_scan.py:compute"
```

## Overlay the force estimates

```python
--8<-- "force_scan.py:plot"
```

![Synthetic replay energy and x force with finite-difference checks](examples/force_scan.png){ .plot }

## Read the result

At zero displacement the energy is **0.213695 eV** and the x force is **−0.326875 eV/Å**. Open circles should fall on the ASE line. This checks the sign, component and calculator interface. It gives no estimate of physical model accuracy.

For a real potential, test smaller steps and check convergence instead of assuming exact agreement. See [checkpoint loading](python-api.md) and [source grouping](source_split.md).
