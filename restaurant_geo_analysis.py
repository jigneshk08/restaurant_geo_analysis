import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Dataset_.csv")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("geo_output")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tables").mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
MIN_CITY = 20       # min restaurants for a city to appear in rankings
MIN_LOC = 20        # min restaurants for a locality to appear in rankings

COUNTRY = {1: "India", 14: "Australia", 30: "Brazil", 37: "Canada", 94: "Indonesia",
           148: "New Zealand", 162: "Philippines", 166: "Qatar", 184: "Singapore",
           189: "South Africa", 191: "Sri Lanka", 208: "Turkey",
           214: "UAE", 215: "United Kingdom", 216: "United States"}
# Accented characters in these names were destroyed (U+FFFD) in the source file
CITY_FIX = {"Bras\ufffd_lia": "Brasilia", "S\ufffd\ufffdo Paulo": "Sao Paulo",
            "\ufffd\ufffdstanbul": "Istanbul"}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * \
        np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# ----------------------------------------------------------------------------
# 1. LOAD + CLEAN
# ----------------------------------------------------------------------------
raw = pd.read_csv(CSV_PATH, encoding="utf-8", encoding_errors="replace")
df = raw.copy()
df["City"] = df["City"].replace(CITY_FIX)
df["Country"] = df["Country Code"].map(COUNTRY).fillna("Other")
df["Rated"] = df["Aggregate rating"] > 0                     # 0 == "Not rated"
df["Rating_rated"] = df["Aggregate rating"].where(df["Rated"])
df["Online"] = df["Has Online delivery"].eq("Yes")
df["Booking"] = df["Has Table booking"].eq("Yes")

# Coordinate validation: (0,0)/zero-axis points, out-of-range values, and points
# > 3 degrees from their city's median location are treated as bad geocodes.
has_xy = (df.Latitude != 0) & (df.Longitude !=
                               0) & df.Latitude.between(-90, 90) & df.Longitude.between(-180, 180)
med = df[has_xy].groupby("City")[["Latitude", "Longitude"]
                                 ].median().add_prefix("med_")
df = df.join(med, on="City")
far = np.hypot(df.Latitude - df.med_Latitude,
               df.Longitude - df.med_Longitude) > 3
df["geo_ok"] = has_xy & ~far
geo = df[df.geo_ok].copy()

print(f"Rows: {len(df):,} | valid coordinates: {len(geo):,} | dropped from maps: {len(df) - len(geo):,}")
print(f"Cities: {df.City.nunique()} | localities: {df.Locality.nunique()} | countries: {df.Country.nunique()}")

# ----------------------------------------------------------------------------
# 2. MAPS
# ----------------------------------------------------------------------------
# 2a. World
fig, ax = plt.subplots(figsize=(14, 7))
sc = ax.scatter(geo.Longitude, geo.Latitude, c=geo["Rating_rated"], s=6, cmap="RdYlGn",
                alpha=0.6, vmin=2, vmax=5)
for c, g in geo.groupby("Country"):
    if len(g) >= 20 and c != "India":
        ax.annotate(c, (g.Longitude.median(), g.Latitude.median()), fontsize=8,
                    xytext=(0, 8), textcoords="offset points", ha="center", weight="bold")
ax.annotate("India", (78, 22), fontsize=9, weight="bold", xytext=(0, -25),
            textcoords="offset points", ha="center")
ax.set(title="Restaurant locations worldwide (colour = rating; grey = not rated)",
       xlabel="Longitude", ylabel="Latitude")
plt.colorbar(sc, ax=ax, label="Aggregate rating", shrink=0.8)
ax.scatter(geo.Longitude[~geo.Rated], geo.Latitude[~geo.Rated],
           s=4, c="lightgrey", alpha=0.4, zorder=0)
plt.tight_layout()
plt.savefig(OUT / "01_world_map.png", dpi=150)
plt.close()

# 2b. India
ind = geo[geo.Country == "India"]
fig, ax = plt.subplots(figsize=(9, 10))
ax.scatter(ind.Longitude[~ind.Rated],
           ind.Latitude[~ind.Rated], s=8, c="lightgrey", alpha=0.5)
sc = ax.scatter(ind.Longitude[ind.Rated], ind.Latitude[ind.Rated], c=ind.Rating_rated[ind.Rated],
                s=10, cmap="RdYlGn", alpha=0.7, vmin=2, vmax=5)
top_ind = ind.City.value_counts().head(12).index
for c in top_ind:
    g = ind[ind.City == c]
    ax.annotate(c, (g.Longitude.median(), g.Latitude.median()), fontsize=8, weight="bold",
                xytext=(6, 6), textcoords="offset points")
ax.set(title="Restaurants across India",
       xlabel="Longitude", ylabel="Latitude", aspect=1.1)
plt.colorbar(sc, ax=ax, label="Aggregate rating", shrink=0.6)
plt.tight_layout()
plt.savefig(OUT / "02_india_map.png", dpi=150)
plt.close()

# 2c. Delhi NCR density
ncr_cities = ["New Delhi", "Gurgaon", "Noida", "Faridabad", "Ghaziabad"]
ncr = geo[geo.City.isin(ncr_cities)]
fig, ax = plt.subplots(figsize=(10, 9))
hb = ax.hexbin(ncr.Longitude, ncr.Latitude, gridsize=55,
               cmap="magma_r", mincnt=1, bins="log")
plt.colorbar(hb, ax=ax, label="Restaurants per hex (log scale)")
for c in ncr_cities:
    g = ncr[ncr.City == c]
    ax.annotate(f"{c} ({len(g):,})", (g.Longitude.median(), g.Latitude.median()),
                fontsize=9, weight="bold", color="navy", xytext=(8, 8), textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))
ax.set(title="Delhi NCR restaurant density",
       xlabel="Longitude", ylabel="Latitude")
plt.tight_layout()
plt.savefig(OUT / "03_delhi_ncr_density.png", dpi=150)
plt.close()

# 2d. Interactive Leaflet map (self-contained HTML, tiles/JS load from CDN in the browser)
pts = [[round(r.Latitude, 5), round(r.Longitude, 5), r["Restaurant Name"], r.City, r.Locality,
        float(r["Aggregate rating"]), r.Cuisines if isinstance(r.Cuisines, str) else "", int(r["Price range"])]
       for _, r in geo.iterrows()]
html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Restaurant map</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}.legend{background:#fff;padding:8px 10px;border-radius:6px;
font:12px sans-serif;line-height:1.5}.legend i{display:inline-block;width:12px;height:12px;margin-right:6px;border-radius:50%}</style>
</head><body><div id="map"></div><script>
const pts = __DATA__;
const map = L.map('map', {preferCanvas:true}).setView([22, 78], 4);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap'}).addTo(map);
function col(r){return r==0?'#999':r<2.5?'#d73027':r<3.5?'#fc8d59':r<4?'#fee08b':r<4.5?'#91cf60':'#1a9850';}
pts.forEach(p=>{L.circleMarker([p[0],p[1]],{radius:4,color:col(p[5]),fillColor:col(p[5]),fillOpacity:.7,weight:.5})
 .bindPopup('<b>'+p[2]+'</b><br>'+p[4]+', '+p[3]+'<br>Rating: '+(p[5]||'not rated')+' | Price range: '+p[7]+'<br>'+p[6]).addTo(map);});
const lg=L.control({position:'bottomright'});lg.onAdd=()=>{const d=L.DomUtil.create('div','legend');
d.innerHTML='<b>Rating</b><br>'+[['#999','Not rated'],['#d73027','< 2.5'],['#fc8d59','2.5-3.5'],['#fee08b','3.5-4.0'],['#91cf60','4.0-4.5'],['#1a9850','4.5+']]
.map(x=>'<i style="background:'+x[0]+'"></i>'+x[1]).join('<br>');return d;};lg.addTo(map);
</script></body></html>""".replace("__DATA__", json.dumps(pts))
(OUT / "interactive_map.html").write_text(html, encoding="utf-8")

# ----------------------------------------------------------------------------
# 3. CONCENTRATION
# ----------------------------------------------------------------------------
city_counts = df.City.value_counts()
share = (city_counts / len(df) * 100).round(2)
cum = share.cumsum()
print("\nTop 10 cities by restaurant count:\n", pd.DataFrame(
    {"n": city_counts, "share_%": share, "cum_%": cum}).head(10))
hhi = ((city_counts / len(df)) ** 2).sum()
print(
    f"\nHerfindahl index (city concentration): {hhi:.3f}  (1 = everything in one city)")
print(f"Top 4 cities hold {cum.iloc[3]:.1f}% of all restaurants")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
top = city_counts.head(15)
sns.barplot(x=top.values, y=top.index, ax=axes[0], color="#e4572e")
axes[0].set(title="Top 15 cities by restaurant count",
            xlabel="Restaurants", ylabel="")
axes[1].plot(range(1, len(cum) + 1), cum.values,
             marker="o", ms=3, color="#2e86ab")
axes[1].axhline(90, ls="--", c="grey")
axes[1].set(title="Cumulative share of restaurants by city rank",
            xlabel="City rank", ylabel="Cumulative % of restaurants")
plt.tight_layout()
plt.savefig(OUT / "04_city_concentration.png", dpi=150)
plt.close()

loc_key = ["Country", "City", "Locality"]
loc_counts = df.groupby(loc_key).size().rename(
    "restaurants").reset_index().sort_values("restaurants", ascending=False)
loc_counts["label"] = loc_counts.Locality + " (" + loc_counts.City + ")"
print("\nTop 10 localities:\n", loc_counts.head(10)[
      ["label", "restaurants"]].to_string(index=False))
print(
    f"Localities with only 1 restaurant: {(loc_counts.restaurants == 1).mean() * 100:.0f}% of {len(loc_counts)}")

fig, ax = plt.subplots(figsize=(10, 7))
t = loc_counts.head(20).iloc[::-1]
ax.barh(t.label, t.restaurants, color="#7a5195")
ax.set(title="Top 20 localities by restaurant count", xlabel="Restaurants")
plt.tight_layout()
plt.savefig(OUT / "05_top_localities.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 4. STATISTICS BY CITY / LOCALITY
# ----------------------------------------------------------------------------


def top_cuisines(series, k=3):
    c = Counter()
    for s in series.dropna():
        c.update(x.strip() for x in s.split(","))
    return ", ".join(f"{n}" for n, _ in c.most_common(k))


def n_cuisines(series):
    return len({x.strip() for s in series.dropna() for x in s.split(",")})


def summarise(groupby_cols):
    g = df.groupby(groupby_cols)
    out = g.agg(restaurants=("Restaurant ID", "size"),
                avg_rating=("Rating_rated", "mean"),
                pct_rated=("Rated", "mean"),
                median_votes=("Votes", "median"),
                avg_price_range=("Price range", "mean"),
                median_cost_for_two_local=("Average Cost for two", "median"),
                pct_online_delivery=("Online", "mean"),
                pct_table_booking=("Booking", "mean"),
                unique_cuisines=("Cuisines", n_cuisines),
                top_cuisines=("Cuisines", top_cuisines)).reset_index()
    for c in ["pct_rated", "pct_online_delivery", "pct_table_booking"]:
        out[c] = (out[c] * 100).round(1)
    return out.round({"avg_rating": 2, "avg_price_range": 2}).sort_values("restaurants", ascending=False)


city_stats = summarise(["Country", "City"])
loc_stats = summarise(["Country", "City", "Locality"])
city_stats.to_csv(OUT / "tables" / "city_stats.csv", index=False)
loc_stats.to_csv(OUT / "tables" / "locality_stats.csv", index=False)

big_cities = city_stats[city_stats.restaurants >= MIN_CITY]
print(f"\nCity stats (>= {MIN_CITY} restaurants), best rated:\n",
      big_cities.sort_values("avg_rating", ascending=False).head(8)[
          ["City", "Country", "restaurants", "avg_rating", "avg_price_range", "top_cuisines"]].to_string(index=False))
print("\nLowest rated:\n", big_cities.sort_values("avg_rating").head(5)[
    ["City", "Country", "restaurants", "avg_rating", "pct_rated"]].to_string(index=False))

# NOTE: 'Average Cost for two' is in local currency, so we compare cities by Price range (1-4)
# and compare cost only within a country.
fig, axes = plt.subplots(1, 2, figsize=(15, 8))
d = big_cities.sort_values("avg_rating")
axes[0].barh(d.City, d.avg_rating, color=plt.cm.RdYlGn(
    (d.avg_rating - 2.2) / 2.2))
axes[0].set(
    title=f"Average rating by city (rated restaurants, n >= {MIN_CITY})", xlabel="Average rating", xlim=(2, 4.8))
d = big_cities.sort_values("avg_price_range")
axes[1].barh(d.City, d.avg_price_range, color="#f4a261")
axes[1].set(title="Average price range by city (1 = cheap, 4 = expensive)",
            xlabel="Price range")
plt.tight_layout()
plt.savefig(OUT / "06_city_rating_price.png", dpi=150)
plt.close()

# Cuisine x city heatmap (share of each city's restaurants serving the cuisine)
top_city_names = city_counts.head(12).index
cuis = df[df.City.isin(top_city_names)].assign(
    c=lambda x: x.Cuisines.str.split(",")).explode("c")
cuis["c"] = cuis.c.str.strip()
top_cu = cuis.c.value_counts().head(12).index
pivot = (cuis[cuis.c.isin(top_cu)].groupby(["City", "c"]).size().unstack(fill_value=0)
         .div(df[df.City.isin(top_city_names)].groupby("City").size(), axis=0) * 100)
fig, ax = plt.subplots(figsize=(13, 7))
sns.heatmap(pivot.loc[top_city_names, top_cu], annot=True, fmt=".0f", cmap="YlOrRd", ax=ax,
            cbar_kws={"label": "% of city's restaurants"})
ax.set(title="Cuisine mix of the 12 biggest cities (% of restaurants serving each cuisine)",
       xlabel="", ylabel="")
plt.tight_layout()
plt.savefig(OUT / "07_cuisine_by_city.png", dpi=150)
plt.close()

# Price-range mix
mix = (df[df.City.isin(top_city_names)].groupby("City")["Price range"].value_counts(normalize=True)
       .unstack().loc[top_city_names] * 100)
mix.plot(kind="barh", stacked=True, figsize=(11, 6), colormap="YlGnBu")
plt.title("Price-range mix in the 12 biggest cities (%)")
plt.xlabel("% of restaurants")
plt.ylabel("")
plt.legend(title="Price range", bbox_to_anchor=(1.01, 1))
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(OUT / "08_price_mix_by_city.png", dpi=150)
plt.close()

# Locality ranking (within NCR since that is where locality sample sizes are large)
big_loc = loc_stats[loc_stats.restaurants >= MIN_LOC]
print(f"\nLocalities with >= {MIN_LOC} restaurants: {len(big_loc)}")
print("Best-rated localities:\n", big_loc.sort_values("avg_rating", ascending=False).head(8)[
    ["Locality", "City", "restaurants", "avg_rating", "avg_price_range"]].to_string(index=False))
print("Lowest-rated localities:\n", big_loc.sort_values("avg_rating").head(5)[
    ["Locality", "City", "restaurants", "avg_rating", "avg_price_range"]].to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
t = big_loc.sort_values("avg_rating", ascending=False)
sel = pd.concat([t.head(10), t.tail(10)]).drop_duplicates()
sel = sel.assign(label=sel.Locality + " (" + sel.City + ")").iloc[::-1]
axes[0].barh(sel.label, sel.avg_rating,
             color=plt.cm.RdYlGn((sel.avg_rating - 2.2) / 2.2))
axes[0].set(
    title=f"Highest & lowest rated localities (n >= {MIN_LOC})", xlabel="Average rating", xlim=(2, 4.8))
sns.scatterplot(data=big_loc, x="avg_price_range", y="avg_rating", size="restaurants", hue="Country",
                sizes=(30, 400), alpha=0.7, ax=axes[1])
axes[1].set(title="Localities: price level vs rating",
            xlabel="Average price range", ylabel="Average rating")
plt.tight_layout()
plt.savefig(OUT / "09_locality_ratings.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 5. SPATIAL PATTERNS
# ----------------------------------------------------------------------------
# 5a. Distance from the centre of each big city vs rating / price (approx centre = median point)
rows = []
for c in big_cities.City:
    g = geo[(geo.City == c) & geo.Rated].copy()
    if len(g) < 30:
        continue
    g["dist_km"] = haversine_km(
        g.Latitude, g.Longitude, g.Latitude.median(), g.Longitude.median())
    g = g[g.dist_km < 60]
    if g.dist_km.nunique() < 5:
        continue
    rows.append({"City": c, "n": len(g),
                 "corr_dist_vs_rating": g.dist_km.corr(g["Aggregate rating"]),
                 "corr_dist_vs_price": g.dist_km.corr(g["Price range"]),
                 "median_dist_km": g.dist_km.median()})
dist_df = pd.DataFrame(rows).sort_values("n", ascending=False).round(3)
dist_df.to_csv(OUT / "tables" /
               "distance_from_centre_correlations.csv", index=False)
print("\nCorrelation with distance from city centre (median point):\n",
      dist_df.to_string(index=False))

# 5b. Delhi NCR: ring analysis around Connaught Place
CP = (28.6315, 77.2167)
n = ncr[ncr.Rated].copy()
n["dist_cp_km"] = haversine_km(n.Latitude, n.Longitude, *CP)
n["ring"] = pd.cut(n.dist_cp_km, [0, 5, 10, 20, 30, 60], labels=[
                   "0-5 km", "5-10 km", "10-20 km", "20-30 km", "30+ km"])
ring = n.groupby("ring", observed=True).agg(restaurants=("Restaurant ID", "size"),
                                            avg_rating=(
                                                "Aggregate rating", "mean"),
                                            avg_price_range=(
                                                "Price range", "mean"),
                                            avg_votes=("Votes", "mean")).round(2)
ring.to_csv(OUT / "tables" / "ncr_rings_from_connaught_place.csv")
print("\nDelhi NCR - rings around Connaught Place:\n", ring)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
ring.restaurants.plot(
    kind="bar", ax=axes[0], color="#e4572e", rot=0, title="Restaurants (rated) by distance")
ring.avg_rating.plot(kind="bar", ax=axes[1], color="#2e86ab",
                     rot=0, title="Avg rating by distance", ylim=(2.5, 4))
ring.avg_price_range.plot(
    kind="bar", ax=axes[2], color="#f4a261", rot=0, title="Avg price range by distance")
for a in axes:
    a.set_xlabel("Distance from Connaught Place")
plt.tight_layout()
plt.savefig(OUT / "10_ncr_distance_rings.png", dpi=150)
plt.close()

# 5c. Hotspots: densest 0.01-degree (~1 km) grid cells in Delhi NCR
cell = ncr.assign(glat=(ncr.Latitude / 0.01).round() * 0.01,
                  glon=(ncr.Longitude / 0.01).round() * 0.01)
hot = (cell.groupby(["glat", "glon"]).agg(restaurants=("Restaurant ID", "size"),
                                          avg_rating=("Rating_rated", "mean"),
                                          locality=(
                                              "Locality", lambda s: s.mode().iat[0]),
                                          city=("City", lambda s: s.mode().iat[0]))
       .sort_values("restaurants", ascending=False).head(10).round(2).reset_index())
hot.to_csv(OUT / "tables" / "ncr_hotspots_1km_cells.csv", index=False)
print("\nTop ~1 km x 1 km hotspots in Delhi NCR:\n", hot.to_string(index=False))

# 5d. Does a locality's size (restaurant count) relate to its rating?
corr = big_loc[["restaurants", "avg_rating",
                "avg_price_range", "pct_online_delivery"]].corr().round(2)
print("\nCorrelation between locality-level metrics:\n", corr)

# 5e. Delivery / booking by city
print("\nOnline delivery & table booking by city (big cities):\n",
      big_cities.sort_values("pct_online_delivery", ascending=False)[
          ["City", "Country", "pct_online_delivery", "pct_table_booking"]].head(10).to_string(index=False))

print(f"\nAll outputs written to: {OUT.resolve()}")
