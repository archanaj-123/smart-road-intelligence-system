import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile, datetime, uuid
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from streamlit_js_eval import get_geolocation
from streamlit_folium import st_folium
import folium
from folium.plugins import MarkerCluster
from geopy.geocoders import Nominatim

st.set_page_config(page_title="Smart Road Intelligence System", layout="wide", page_icon="🛣️")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@600;700&family=Inter:wght@300;400;500&display=swap');
.stApp{background:linear-gradient(135deg,#0a0f1e,#0d1b3e,#091428);color:#e2e8f0;font-family:'Inter',sans-serif}
h1,h2,h3{font-family:'Rajdhani',sans-serif;letter-spacing:1px}h1{font-size:2.8rem;font-weight:700;color:#fff}
h2,h3{color:#60a5fa}.block-container{padding:2rem 3rem}
[data-testid="metric-container"]{background:linear-gradient(135deg,rgba(37,99,235,.15),rgba(59,130,246,.05));border:1px solid rgba(96,165,250,.2);border-radius:16px;padding:20px}
.stButton>button{background:linear-gradient(to right,#1d4ed8,#3b82f6);color:#fff;border-radius:10px;border:none;font-family:'Rajdhani',sans-serif;font-weight:600;padding:.5rem 1.5rem;transition:all .3s}
.stButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 25px rgba(59,130,246,.4)}
.card{background:linear-gradient(135deg,rgba(30,58,138,.3),rgba(17,24,39,.8));border:1px solid rgba(96,165,250,.25);border-radius:16px;padding:20px;margin:10px 0}
.tid{font-family:'Rajdhani',monospace;font-size:.85rem;color:#60a5fa;letter-spacing:2px}
.badge{display:inline-block;padding:4px 14px;border-radius:20px;font-size:.8rem;font-weight:600}
.b-safe{background:rgba(34,197,94,.2);color:#4ade80;border:1px solid rgba(34,197,94,.3)}
.b-low{background:rgba(234,179,8,.2);color:#facc15;border:1px solid rgba(234,179,8,.3)}
.b-mod{background:rgba(249,115,22,.2);color:#fb923c;border:1px solid rgba(249,115,22,.3)}
.b-sev{background:rgba(239,68,68,.2);color:#f87171;border:1px solid rgba(239,68,68,.3)}
.ann{background:linear-gradient(135deg,rgba(99,102,241,.15),rgba(139,92,246,.05));border:1px solid rgba(139,92,246,.3);border-radius:16px;padding:20px;margin:10px 0}
div[data-testid="stSidebarContent"]{background:linear-gradient(180deg,#0d1b3e,#0a0f1e);border-right:1px solid rgba(96,165,250,.15)}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_model(): return YOLO("best.pt")

@st.cache_resource
def train_ann():
    X = [[0,0,0],[0,0,0],[1,.55,2],[2,.6,4],[3,.65,6],[4,.7,8],[5,.72,10],
         [6,.75,12],[7,.73,14],[8,.8,20],[9,.85,25],[10,.88,30],[12,.9,35]]
    y = ["Safe","Safe","Low","Low","Low","Moderate","Moderate","Moderate",
         "Moderate","Severe","Severe","Severe","Severe"]
    clf = MLPClassifier(hidden_layer_sizes=(16,8), max_iter=500, random_state=42)
    clf.fit(X, y); return clf

model, ann = load_model(), train_ann()
geolocator = Nominatim(user_agent="road_ai_v2")

def geo_name(lat, lon):
    try: return geolocator.reverse((lat, lon), language='en').address
    except: return f"{lat:.4f}, {lon:.4f}"

BADGE = {"Safe":"b-safe","Low":"b-low","Moderate":"b-mod","Severe":"b-sev"}
ICONS = {"Safe":"✅ Safe","Low":"⚠️ Low","Moderate":"🚧 Moderate","Severe":"❌ Severe"}
RECS  = {"Safe":"No action required.","Low":"Schedule inspection within 30 days.",
         "Moderate":"Maintenance within 2 weeks.","Severe":"⚠️ Immediate repair required!"}
COLOR_MAP = {"Safe":"green","Low":"orange","Moderate":"red","Severe":"darkred"}

def dark_fig():
    fig, ax = plt.subplots()
    fig.patch.set_facecolor('#0d1b3e'); ax.set_facecolor('#0a0f1e')
    for sp in ax.spines.values(): sp.set_color('#1e3a8a')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(colors='#93c5fd'); return fig, ax

def detect(image, location, lat, lon):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    image.save(tmp.name)
    res = model.predict(tmp.name, conf=0.3)
    boxes = res[0].boxes; count = len(boxes)
    confs = [float(b.conf[0]) for b in boxes] if count else []
    avg_conf = np.mean(confs) if confs else 0.0
    w, h = image.size
    box_px = sum(float((b.xyxy[0][2]-b.xyxy[0][0])*(b.xyxy[0][3]-b.xyxy[0][1])) for b in boxes) if count else 0
    dmg = round(box_px/(w*h)*100, 2)
    sev = ann.predict([[count, avg_conf, dmg]])[0]
    risk = min(count*10+int(dmg), 100)
    st.session_state.total_images += 1
    st.session_state.total_potholes += count
    entry = dict(id=str(uuid.uuid4())[:8].upper(), time=datetime.datetime.now(),
                 location=location, lat=lat, lon=lon, potholes=count, severity=sev,
                 risk=risk, avg_confidence=round(avg_conf,3), damage_area_pct=dmg, status="Pending")
    st.session_state.history.append(entry)
    return res[0].plot(), count, sev, risk, confs, dmg, avg_conf

for k,v in dict(history=[],complaints=[],total_images=0,total_potholes=0,
                lat=11.0168,lon=76.9558,place_name="Coimbatore, Tamil Nadu").items():
    if k not in st.session_state: st.session_state[k] = v

ss = st.session_state

# SIDEBAR
st.sidebar.image("https://img.icons8.com/fluency/96/road.png", width=60)
st.sidebar.title("🛣️ Road AI")
st.sidebar.markdown("---")
role = st.sidebar.radio("**Select Role**", ["👤 Public User","🏛️ Municipality Admin"])
st.sidebar.markdown("---")
st.sidebar.info("Citizen Portal" if role=="👤 Public User" else "Admin Panel — manage complaints & analytics.")
st.sidebar.caption("Smart Road Intelligence System v2.0")

# HEADER
st.markdown("# 🛣️ Smart Road Intelligence System")
st.caption("AI-powered road condition analysis · Citizen reporting · Municipality dashboard")
c1,c2,c3,c4 = st.columns(4)
c1.metric("📷 Images Analyzed", ss.total_images)
c2.metric("🕳️ Total Anomalies", ss.total_potholes)
c3.metric("📋 Complaints Filed", len(ss.complaints))
c4.metric("⏳ Pending Repairs", sum(1 for c in ss.complaints if c["status"]=="Pending"))
st.markdown("---")

def location_map():
    loc = get_geolocation()
    if loc:
        ss.lat, ss.lon = loc["coords"]["latitude"], loc["coords"]["longitude"]
        ss.place_name = geo_name(ss.lat, ss.lon)
        st.success(f"📍 {ss.place_name}")
    else:
        st.warning("Click map to set location manually.")
    m = folium.Map([ss.lat, ss.lon], zoom_start=14)
    folium.Marker([ss.lat, ss.lon], popup="You", icon=folium.Icon(color="blue",icon="user")).add_to(m)
    md = st_folium(m, width=700, height=300)
    if md and md.get("last_clicked"):
        ss.lat, ss.lon = md["last_clicked"]["lat"], md["last_clicked"]["lng"]
        ss.place_name = geo_name(ss.lat, ss.lon)
        st.success(f"📍 {ss.place_name}")

# ── PUBLIC USER ──────────────────────────────────────────────────────────────
if role == "👤 Public User":
    tab1, tab2, tab3 = st.tabs(["📸 Report Damage","📍 Live Map","📋 My Complaints"])

    with tab1:
        st.subheader("📍 Step 1 — Location"); location_map()
        st.markdown("---"); st.subheader("📸 Step 2 — Upload Image")
        mode = st.radio("", ["Upload Image","Use Camera"], horizontal=True)
        image = None
        if mode == "Upload Image":
            f = st.file_uploader("Upload road image", type=["jpg","jpeg","png"])
            if f: image = Image.open(f)
        else:
            cam = st.camera_input("Capture road image")
            if cam: image = Image.open(cam)

        if image:
            col1, col2 = st.columns(2)
            col1.image(image, caption="📷 Original", use_column_width=True)
            with st.spinner("🔍 Analyzing…"):
                out_img, count, sev, risk, confs, dmg, avg_conf = detect(image, ss.place_name, ss.lat, ss.lon)
            col2.image(out_img, caption="🤖 AI Detection", use_column_width=True)

            st.markdown("---"); st.subheader("🧠 Results")
            r1,r2,r3,r4 = st.columns(4)
            r1.metric("🕳️ Potholes", count); r2.metric("⚠️ Risk", f"{risk}/100")
            r3.metric("📐 Damage", f"{dmg}%"); r4.metric("🎯 Confidence", f"{avg_conf:.1%}")
            st.markdown(f'<div class="ann">🧠 <b>ANN Severity:</b> <code>{sev}</code><br>'
                        f'<small>Input: [potholes={count}, conf={avg_conf:.3f}, dmg={dmg}%] · MLP 16→8</small></div>',
                        unsafe_allow_html=True)

            if confs:
                st.subheader("📊 Confidence Scores")
                fig, ax = dark_fig()
                ax.bar([f"P{i+1}" for i in range(len(confs))], confs, color='#3b82f6', edgecolor='#60a5fa')
                ax.set_ylim(0,1); ax.axhline(.5,color='#f87171',linestyle='--',alpha=.7)
                ax.set_ylabel("Confidence",color='#93c5fd'); ax.set_xlabel("Pothole",color='#93c5fd')
                st.pyplot(fig); plt.close()

            {"Safe":st.success,"Low":st.info,"Moderate":st.warning,"Severe":st.error}.get(sev,st.info)(f"**{ICONS[sev]}** — {RECS[sev]}")

            st.markdown("---"); st.subheader("📋 Step 3 — File Complaint")
            name  = st.text_input("Your Name (optional)")
            phone = st.text_input("Phone (optional)")
            notes = st.text_area("Additional Notes")

            if st.button("🚨 Submit Complaint to Municipality", use_container_width=True):
                ticket = dict(
                    ticket_id="RD-"+str(uuid.uuid4())[:6].upper(),
                    time=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                    location=ss.place_name, lat=ss.lat, lon=ss.lon,
                    potholes=count, severity=sev, risk=risk, damage_area_pct=dmg, avg_confidence=avg_conf,
                    reporter_name=name or "Anonymous", reporter_phone=phone or "N/A",
                    notes=notes or "N/A", status="Pending",
                    assigned_to="PWD Division - Auto Assigned",
                    priority="HIGH" if sev=="Severe" else ("MEDIUM" if sev=="Moderate" else "LOW")
                )
                ss.complaints.append(ticket)
                st.balloons(); st.success(f"✅ Ticket filed: **{ticket['ticket_id']}**")
                st.markdown(f"""<div class="card">
                    <div class="tid">COMPLAINT TICKET · {ticket['ticket_id']}</div>
                    <p>📍 {ticket['location']}</p><p>🕐 {ticket['time']}</p>
                    <p>🕳️ {ticket['potholes']} potholes · <span class="badge {BADGE[sev]}">{sev}</span></p>
                    <p>📐 Damage: {dmg}% · ⚠️ Risk: {risk}/100 · 🔴 {ticket['priority']}</p>
                    <p>🏛️ {ticket['assigned_to']} · Status: <b style="color:#facc15">Pending</b></p>
                </div>""", unsafe_allow_html=True)

    with tab2:
        st.subheader("🗺️ Road Damage Map")
        m2 = folium.Map([ss.lat, ss.lon], zoom_start=13)
        mc = MarkerCluster().add_to(m2)
        for c in ss.complaints:
            folium.Marker([c["lat"],c["lon"]],
                popup=folium.Popup(f"<b>{c['ticket_id']}</b><br>{c['severity']}<br>{c['potholes']} potholes<br>{c['status']}", max_width=200),
                icon=folium.Icon(color=COLOR_MAP.get(c["severity"],"blue"), icon="warning-sign", prefix="glyphicon")
            ).add_to(mc)
        if not ss.complaints: st.info("No complaints yet.")
        st_folium(m2, width=800, height=500)
        st.markdown("<div style='display:flex;gap:20px;padding:10px;background:rgba(255,255,255,.05);border-radius:10px'>🟢 Safe &nbsp; 🟠 Low &nbsp; 🔴 Moderate &nbsp; ⚫ Severe</div>", unsafe_allow_html=True)

    with tab3:
        st.subheader("📋 My Complaints")
        if not ss.complaints: st.info("No complaints filed yet.")
        for c in reversed(ss.complaints):
            st.markdown(f"""<div class="card">
                <div style='display:flex;justify-content:space-between'>
                    <div class="tid">{c['ticket_id']}</div>
                    <span class="badge {BADGE[c['severity']]}">{c['severity']}</span>
                </div>
                <p style='color:#94a3b8'>📍 {c['location'][:60]}…</p>
                <p>🕳️ {c['potholes']} potholes · 📐 {c['damage_area_pct']}% · ⚠️ {c['risk']}/100 · 🔴 {c['priority']}</p>
                <p>🕐 {c['time']} · Status: <b>{c['status']}</b></p>
            </div>""", unsafe_allow_html=True)

# ── MUNICIPALITY ADMIN ───────────────────────────────────────────────────────
else:
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Analytics","🗺️ Pothole Map","📋 Manage Complaints","📥 Export"])

    with tab1:
        st.subheader("📊 Analytics Dashboard")
        if not ss.complaints: st.warning("No data yet.")
        else:
            df = pd.DataFrame(ss.complaints)
            a1,a2,a3,a4 = st.columns(4)
            a1.metric("Total Complaints", len(df)); a2.metric("Severe Cases", len(df[df["severity"]=="Severe"]))
            a3.metric("Avg Risk Index", f"{df['risk'].mean():.1f}"); a4.metric("Avg Damage Area", f"{df['damage_area_pct'].mean():.1f}%")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Severity Distribution**")
                sc = df["severity"].value_counts()
                fig,ax = plt.subplots(); fig.patch.set_facecolor('#0d1b3e'); ax.set_facecolor('#0a0f1e')
                ax.pie(sc.values, labels=sc.index, autopct='%1.1f%%',
                       colors=['#4ade80','#facc15','#fb923c','#f87171'][:len(sc)], textprops={'color':'white'})
                st.pyplot(fig); plt.close()
            with col2:
                st.markdown("**Risk Index per Complaint**")
                fig,ax = dark_fig()
                ax.bar(range(len(df)), df["risk"], color='#3b82f6', edgecolor='#60a5fa')
                ax.set_ylabel("Risk Index",color='#93c5fd'); ax.set_xlabel("Complaint #",color='#93c5fd')
                st.pyplot(fig); plt.close()
            st.markdown("**Priority Queue**")
            st.dataframe(df[["ticket_id","location","severity","risk","potholes","damage_area_pct","status","time"]]
                         .sort_values("risk",ascending=False), use_container_width=True)

    with tab2:
        st.subheader("🗺️ Pothole Heatmap")
        m3 = folium.Map([ss.lat, ss.lon], zoom_start=12)
        for c in ss.complaints:
            folium.CircleMarker([c["lat"],c["lon"]], radius=10+c["risk"]//10,
                popup=folium.Popup(f"<b>{c['ticket_id']}</b><br>Severity: {c['severity']}<br>Risk: {c['risk']}/100<br>Status: {c['status']}", max_width=200),
                color=COLOR_MAP.get(c["severity"],"blue"), fill=True,
                fill_color=COLOR_MAP.get(c["severity"],"blue"), fill_opacity=.6).add_to(m3)
        if not ss.complaints: st.info("No data.")
        st_folium(m3, width=900, height=500)

    with tab3:
        st.subheader("📋 Complaint Management")
        if not ss.complaints: st.warning("No complaints.")
        for i, c in enumerate(ss.complaints):
            with st.expander(f"🎫 {c['ticket_id']} · {c['severity']} · {c['location'][:40]}… · {c['status']}"):
                col1, col2 = st.columns([2,1])
                with col1:
                    st.markdown(f"""<div class="card">
                        <div class="tid">{c['ticket_id']}</div>
                        <p>📍 {c['location']}</p><p>🕐 {c['time']}</p>
                        <p>👤 {c['reporter_name']} · {c['reporter_phone']}</p>
                        <p>🕳️ {c['potholes']} · 📐 {c['damage_area_pct']}% · ⚠️ <span class="badge {BADGE[c['severity']]}">{c['severity']}</span></p>
                        <p>🎯 Risk:{c['risk']}/100 · 🔴 {c['priority']}</p>
                        <p>📝 {c['notes']}</p><p>🏛️ {c['assigned_to']}</p>
                    </div>""", unsafe_allow_html=True)
                with col2:
                    ns = st.selectbox("Status",["Pending","Under Review","Fixed"],
                                      index=["Pending","Under Review","Fixed"].index(c["status"]), key=f"s{i}")
                    na = st.text_input("Assigned To", value=c["assigned_to"], key=f"a{i}")
                    an = st.text_area("Admin Note", key=f"n{i}")
                    if st.button("💾 Update", key=f"u{i}", use_container_width=True):
                        ss.complaints[i].update(status=ns, assigned_to=na)
                        if an: ss.complaints[i]["notes"] += f" | Admin: {an}"
                        st.success(f"✅ {c['ticket_id']} → {ns}"); st.rerun()

    with tab4:
        st.subheader("📥 Export Reports")
        if not ss.complaints: st.warning("No data to export.")
        else:
            df = pd.DataFrame(ss.complaints)
            st.dataframe(df, use_container_width=True)
            st.download_button("⬇️ Download CSV", df.to_csv(index=False),
                f"road_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                "text/csv", use_container_width=True)
            st.markdown(f"""<div style='background:rgba(37,99,235,.1);border-left:4px solid #3b82f6;border-radius:0 12px 12px 0;padding:15px 20px;margin:10px 0'>
                <b>Total Complaints:</b> {len(df)} &nbsp;|&nbsp; <b>Severe:</b> {len(df[df['severity']=='Severe'])} &nbsp;|&nbsp;
                <b>Total Potholes:</b> {df['potholes'].sum()} &nbsp;|&nbsp; <b>Avg Risk:</b> {df['risk'].mean():.1f} &nbsp;|&nbsp;
                <b>Avg Damage:</b> {df['damage_area_pct'].mean():.1f}% &nbsp;|&nbsp;
                <b>Pending:</b> {len(df[df['status']=='Pending'])} &nbsp;|&nbsp; <b>Fixed:</b> {len(df[df['status']=='Fixed'])}
            </div>""", unsafe_allow_html=True)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#475569;font-family:Rajdhani;letter-spacing:2px'>SMART ROAD INTELLIGENCE SYSTEM · AI-POWERED INFRASTRUCTURE MONITORING · v2.0</div>", unsafe_allow_html=True)