# Retail Intelligence Explorer
Run on your Mac or any Python environment (Python 3.10+):

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open the local URL printed by Streamlit. The app downloads the original UCI dataset on first use; alternatively upload your existing Online_Retail.csv, XLSX or ZIP in the sidebar. No data is bundled. The app uses the notebook's actual statistical definitions, retaining negative quantities and administrative descriptions. The cart explorer is an additional descriptive feature, not a validated predictive model. The app is not deployed publicly. Syntax checked; full runtime with UCI data has not been verified in this environment.

## Editorial edition (V2)
Forbes-inspired, independent design: charcoal navigation, warm paper background, serif masthead, blue and gold accents. Plotly charts support hover, zoom, pan and high-resolution PNG export. New controls include overview time resolution and metrics, demand heatmap product and effect filters, PCA cluster filtering, and cart recommendation ranking and export. Existing statistical computations are retained. Syntax checked; full Streamlit runtime and live dataset download were not tested in the build environment.
