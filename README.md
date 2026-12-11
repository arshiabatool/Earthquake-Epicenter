# Spatial Clusters of Earthquakes in Pakistan, 2000–2025

Interactive website for the Spatial Analytical Methods term project (NUST Islamabad).
Plain HTML, CSS and JavaScript: no build step.

## Publish on GitHub Pages
1. Create a new repository on GitHub (for example `earthquake-clusters-pakistan`).
2. Upload everything in this folder to the repository root (`index.html` must be at the top level).
3. Go to **Settings → Pages**, set **Source** to *Deploy from a branch*, choose branch `main` and folder `/ (root)`, then Save.
4. After a minute the site is live at `https://<your-username>.github.io/<repository-name>/`.

## Run locally
Open `index.html` in a browser (needs internet for the map tiles).

## Files
- `index.html`, `style.css`, `app.js`: the page
- `data/data.js`: epicentres, 0.5° grid results and tables used by the page
- `figures/`: the nine report figures
- `downloads/`: CSV, GeoJSON and JSON outputs
- `code/`: Python scripts (analysis.py, plots.py)

Data: USGS ComCat. Basemap © OpenStreetMap contributors.
