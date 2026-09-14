"""Create an educational GWAS summary from simulated or PLINK results.

The simulated data are not biological observations. The association test uses a
large-sample normal approximation; use PLINK for an actual analysis.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'plots_tables'


def simulate(seed=42):
    rng = np.random.default_rng(seed)
    n, per_chr = 400, 150
    records = []
    # Each variant is tested independently against the same simulated trait.
    phenotype = rng.normal(size=n)
    for chrom in range(1, 23):
        for index in range(per_chr):
            genotype = rng.binomial(2, rng.uniform(0.1, 0.5), size=n).astype(float)
            if chrom == 11 and index == 75:
                # A deliberately planted association makes the example visible.
                genotype = np.clip(np.rint(1 + 0.3 * phenotype + rng.normal(0, 1, n)), 0, 2)
            x = genotype - genotype.mean()
            y = phenotype - phenotype.mean()
            denominator = np.dot(x, x)
            beta = np.dot(x, y) / denominator
            residual = y - beta * x
            se = math.sqrt(np.dot(residual, residual) / (n - 2) / denominator)
            p = math.erfc(abs(beta / se) / math.sqrt(2))
            records.append((chrom, f'example_{chrom}_{index + 1}', (index + 1) * 500_000, p))
    return pd.DataFrame(records, columns=['CHR', 'SNP', 'BP', 'P'])


def load_results(path):
    data = pd.read_csv(path, sep=r'\s+')
    if 'TEST' in data.columns:
        data = data[data['TEST'] == 'ADD']
    required = ['CHR', 'SNP', 'BP', 'P']
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f'Missing columns: {", ".join(sorted(missing))}')
    data = data[required].copy()
    for col in ['CHR', 'BP', 'P']:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    data = data.dropna(subset=required)
    data = data[(data.CHR.between(1, 22)) & (data.CHR % 1 == 0) & (data.BP >= 0) & (data.P > 0) & (data.P <= 1)]
    if data.empty:
        raise ValueError('No valid autosomal rows with 0 < P <= 1 found.')
    data['CHR'] = data['CHR'].astype(int)
    return data.sort_values(['CHR', 'BP', 'SNP']).reset_index(drop=True)


def font(size):
    for path in ['C:/Windows/Fonts/arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def chart(title, subtitle, xlabel, ylabel, points, x_max, y_max, filename, ticks=None, diagonal=False, threshold=None):
    width, height = 1400, 800
    left, top, right, bottom = 115, 125, 1350, 680
    image = Image.new('RGB', (width, height), '#ffffff')
    draw = ImageDraw.Draw(image)
    draw.text((left, 25), title, fill='#172b45', font=font(30))
    draw.text((left, 72), subtitle, fill='#52677e', font=font(18))
    def xy(x, y):
        return (left + x / x_max * (right - left), bottom - y / y_max * (bottom - top))
    for i in range(6):
        y = y_max * i / 5
        px, py = xy(0, y)
        draw.line((left, py, right, py), fill='#e5ebf0', width=1)
        draw.text((left - 55, py - 9), f'{y:.1f}', fill='#52677e', font=font(16))
    draw.line((left, top, left, bottom, right, bottom), fill='#52677e', width=2)
    if diagonal:
        end = min(x_max, y_max)
        draw.line((*xy(0, 0), *xy(end, end)), fill='#db6a53', width=3)
    if threshold is not None and threshold <= y_max:
        py = xy(0, threshold)[1]
        draw.line((left, py, right, py), fill='#db6a53', width=2)
        draw.text((right - 225, py - 24), 'p = 5e-8', fill='#b04d3a', font=font(16))
    for x, y, color in points:
        px, py = xy(x, y)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
    if ticks:
        for x, label in ticks:
            px, _ = xy(x, 0)
            draw.text((px - 8, bottom + 12), str(label), fill='#52677e', font=font(14))
    else:
        for i in range(6):
            x = x_max * i / 5
            px, _ = xy(x, 0)
            draw.text((px - 12, bottom + 12), f'{x:.1f}', fill='#52677e', font=font(15))
    draw.text(((left + right) / 2 - 90, 745), xlabel, fill='#172b45', font=font(20))
    draw.text((left, 100), ylabel, fill='#172b45', font=font(16))
    image.save(OUT / filename)


def write_outputs(data, label):
    OUT.mkdir(parents=True, exist_ok=True)
    data = data.sort_values(['CHR', 'BP', 'SNP']).copy()
    data.to_csv(OUT / 'association_results.csv', index=False)
    top = data.sort_values(['P', 'BP', 'SNP']).groupby('CHR', sort=True).head(1).sort_values('CHR')
    top.to_csv(OUT / 'top_variant_per_chromosome.csv', index=False)
    offsets, ticks, offset = {}, [], 0
    for chrom, group in data.groupby('CHR', sort=True):
        offsets[chrom] = offset
        ticks.append((offset + (group.BP.min() + group.BP.max()) / 2, chrom))
        offset += max(group.BP.max(), 1) + 1_000_000
    logp = -np.log10(data.P.to_numpy())
    colors = ['#175d85', '#54a5a0']
    points = [(offsets[c] + bp, p, colors[i % 2]) for i, (c, bp, p) in enumerate(zip(data.CHR, data.BP, logp))]
    # Color by chromosome, not by row.
    points = [(x, y, colors[(int(c) - 1) % 2]) for (x, y, _), c in zip(points, data.CHR)]
    chart('Manhattan plot', label, 'Chromosome', '-log10(p)', points, offset, max(8.5, float(logp.max()) * 1.08), 'manhattan.png', ticks=ticks, threshold=-math.log10(5e-8))
    observed = -np.log10(np.sort(data.P.to_numpy()))
    expected = -np.log10((np.arange(1, len(data) + 1) - 0.5) / len(data))
    limit = max(float(expected.max()), float(observed.max())) * 1.05
    chart('P-value Q–Q plot', label, 'Expected -log10(p)', 'Observed -log10(p)', [(x, y, '#175d85') for x, y in zip(expected, observed)], limit, limit, 'qq_plot.png', diagonal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, help='PLINK 1.9 .assoc.linear file; omit for simulated data')
    args = parser.parse_args()
    data = load_results(args.results) if args.results else simulate()
    label = f'PLINK results: {args.results.name}' if args.results else 'Simulated data • educational example only'
    write_outputs(data, label)
    print(f'Wrote {len(data):,} associations and plots to {OUT}')


if __name__ == '__main__':
    main()

