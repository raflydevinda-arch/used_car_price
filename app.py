import joblib, numpy as np, pandas as pd, streamlit as st
from train import prepare, FEATURES_BIN

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="centered")

@st.cache_resource
def load():
    return joblib.load("model.joblib")

bundle = load()
model, meta = bundle["model"], bundle["meta"]

st.title("🚗 Used Car Price Predictor")
st.caption(f"Trained on {meta['n_rows']} Indonesian used-car listings · model: {meta['best']} "
           f"· CV R² {meta['results'][meta['best']]['R2']:.2f}")

c1, c2 = st.columns(2)
brand = c1.selectbox("Brand", meta["brands"], index=meta["brands"].index("Toyota"))
car = c2.selectbox("Car name / variant", meta["cars"][brand])
year = c1.slider("Year", meta["year_min"], meta["year_max"], 2018)
mileage = c2.number_input("Mileage (km)", 0, 400_000, 60_000, step=1000)
location = c1.selectbox("Location", meta["locations"])
transmission = c2.radio("Transmission", ["Automatic", "Manual"], horizontal=True)
plate = c1.radio("Plate type", ["odd plate", "even plate"], horizontal=True)

st.subheader("Features")
cols = st.columns(3)
feats = {f: int(cols[i % 3].checkbox(f.title())) for i, f in enumerate(FEATURES_BIN)}

if st.button("Predict price", type="primary", use_container_width=True):
    row = pd.DataFrame([{"car name": car, "brand": brand, "year": year,
                         "mileage (km)": mileage / 1000,  # dataset stores thousands of km
                         "location": location, "transmission": transmission,
                         "plate type": plate, **feats}])
    log_p = model.predict(prepare(row))[0]
    price = float(np.exp(log_p))
    lo, hi = np.exp(log_p - meta["resid_std"]), np.exp(log_p + meta["resid_std"])
    st.metric("Estimated price", f"Rp {price:,.0f}".replace(",", "."))
    st.write(f"Likely range: **Rp {lo:,.0f} – Rp {hi:,.0f}**".replace(",", "."))
    st.caption("Range = ±1 standard deviation of cross-validated error. Estimate only.")
