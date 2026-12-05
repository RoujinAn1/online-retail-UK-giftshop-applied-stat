# The Gift Shop Ledger: Online Retail interactive data browser

An interactive website exploring the UCI Online Retail dataset (a UK online gift
wholesaler, Dec 2010 – Dec 2011, 541,909 line items). It is built on the analysis in
`analysis/Online_Retail_Transactions_Roujin_An.ipynb` (Roujin An, Applied Statistics &
Data Science I, EN.553.413/613).

## Just want to look at it?

**Double-click `index.html`.** It opens in any modern browser (Chrome, Safari, Firefox,
Edge) on a computer or phone. Everything is inside that one file, including the data,
the charting library and the fonts, so it needs no internet, installs or server.

If you're emailing it and the `.html` attachment gets blocked, send the zip instead.

## What you can do in it

- **Sidebar filters** (left on desktop, "Menu & filters" on phones): pick countries
  and a date range, and everything in the Overview section updates: headline numbers,
  the trend line, top-20 products, the weekday × hour chart and the country ranking.
  You can also drag across the trend chart to set dates, or click a country bar to focus on it.
- **Trend line**: net revenue, units, invoices or line items; daily, weekly or monthly.
- **Product browser**: search and sort all 4,223 products, three product maps, a profile
  for each product, and a **compare-over-time** line chart for up to six products.
- **Seasonality**: the November test, plus the product × month heatmap with adjustable
  **FDR α**, effect measure (log₂ fold change, % change or difference) and a minimum
  effect; each cell opens daily sales, a monthly-mean line and a month-vs-rest box plot.
  All 240 tests are in a sortable table.
- **Market basket**: co-purchase matrix by **lift, support or conditional probability**,
  an associations table for any top-50 product, strongest pairs, and PCA with
  **selectable axes**.
- **Recommender**: "any item" mode (2,566 products) or **exact-basket** mode (top 50,
  with minimum matches, rank-by and top-N controls).
- **CSV export** on every table. "Download CSV" works when you open `index.html`
  directly; inside some embedded viewers downloads are blocked, so "Copy CSV" is there too.

Several of these controls follow the "Retail Observatory" Streamlit prototype
(`extras/streamlit_app/`), rebuilt here in D3 so the site stays a single offline file.

## What's in this folder

```
index.html                  the finished website (self-contained; open this)
README.md                   this file
analysis/
  Online_Retail_Transactions_Roujin_An.ipynb   the original analysis notebook
src/
  compute.py                recomputes every number on the site from the raw data
  build_site.py             assembles index.html from the template + computed data
  template.html             the site itself: HTML, CSS and D3 JavaScript
  requirements.txt          Python packages compute.py needs
  data/bundle.json          the computed results the site displays (2.4 MB)
  vendor/                   D3 v7.9.0 and the two fonts, with their licenses
data/                       raw data goes here (not included, 23 MB; downloaded on demand)
extras/streamlit_app/       the Streamlit prototype these controls were adapted from (needs Python; not tested here)
```

## How it works

1. **`compute.py`** (Python: pandas, SciPy, statsmodels, scikit-learn) reads the raw
   transactions and reproduces the notebook's analysis: monthly and daily revenue,
   data-quality counts, per-product statistics, the November Welch's t-test and
   bootstrap, the product × month Welch tests with Benjamini–Hochberg FDR, the
   co-purchase lift matrix with Jaccard clustering, PCA + k-means, and
   "frequently bought with" partners for every product on 30 or more invoices.
   It also writes pre-aggregated day × country, day × hour × country and
   product × month × country tables so the browser can apply the sidebar filters
   exactly, plus each top-50 product basket for the exact-basket recommender.
   It writes the results to `src/data/bundle.json`.
2. **`build_site.py`** injects that JSON, plus D3 and the fonts, into `template.html`
   and writes `index.html`.
3. In the browser, **D3.js** draws every chart from the embedded data and handles all
   interaction (hover/tap tooltips, zoom, search, sorting, filters, the cart
   recommender). Nothing is sent anywhere; it all runs locally in the page.

## Rebuild it yourself

Requires Python 3.9+. The finished `index.html` is about 2.9 MB, and `src/data/bundle.json` about 2.4 MB.

```bash
cd src
pip install -r requirements.txt
python compute.py        # downloads the UCI data into ../data if it isn't there (~2 min)
python build_site.py     # writes ../index.html
```

Options:

- `python compute.py --data path/to/Online_Retail.csv` uses a CSV or XLSX you already have.
- `python build_site.py --cdn` makes a slightly smaller `index.html` that loads D3 and
  the fonts from the internet instead of embedding them.

To change the design or add a chart, edit `src/template.html`, then run
`python build_site.py` again. You only need `compute.py` again if the analysis changes.

## Notes on the numbers

- Revenue = Quantity × UnitPrice. Cancellations (invoices starting with "C") are kept
  as negative revenue, so all totals are **net**.
- Products are identified by **Description**, because 650 stock codes map to more than
  one description.
- The random-forest metrics in the Recommendation section are taken from the notebook's
  printed output, not recomputed here.
- PCA uses the exact SVD solver, so repeated runs give identical clusters. Cluster
  membership can differ slightly from the notebook run, which used scikit-learn's
  default randomized solver without a seed.

## Credits and citation

**Dataset** (CC BY 4.0):
Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

**Paper introducing the dataset:**
Chen, D., Sain, S. L., & Guo, K. (2012). Data mining for the online retail industry:
A case study of RFM model-based customer segmentation using data mining.
*Journal of Database Marketing & Customer Strategy Management, 19*(3), 197–208. https://doi.org/10.1057/dbm.2012.17

BibTeX for both is in the website's Methods section ("Data source & citation").

**Analysis:** Roujin An, course project for Applied Statistics & Data Science I (EN.553.413/613).

**Software:** D3.js v7.9.0, ISC license (`src/vendor/LICENSE-d3.txt`).
Fonts: Fraunces and Figtree, SIL Open Font License (`src/vendor/fonts/`).
