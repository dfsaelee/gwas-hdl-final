# HDL GWAS

A genome-wide association analysis workflow using simulated data. It tests variants, displays p-values, and reports the top variant on each chromosome.

## Run

```sh
python -m pip install numpy pandas Pillow
python gwas-hdl/project/analysis.py
```

The script writes results to [plots_tables](gwas-hdl/plots_tables/). To plot PLINK 1.9 results, run `python gwas-hdl/project/analysis.py --results path/to/hdl.assoc.linear`.

## Results

![Manhattan plot of simulated association p-values](gwas-hdl/plots_tables/manhattan.png)

![Q–Q plot of simulated association p-values](gwas-hdl/plots_tables/qq_plot.png)
