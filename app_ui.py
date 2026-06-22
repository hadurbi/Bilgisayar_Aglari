import streamlit as st
import networkx as nx
import pandas as pd
import random
import time
import math
import numpy as np
import plotly.graph_objects as go
from network_generator import NetworkGenerator
from ACO import AntColonyOptimization
from GA import GeneticAlgorithm
from RL import QLearningAlgorithm
from utils import CostCalculator

# ------------------------------------------------------------------------------
# SAYFA YAPILANDIRMASI & TEMA (PAGE CONFIGURATION & THEME)
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="OrbitalComm Komuta Merkezi",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# YUKSEK KALITE ASKERI / GLASSMORPHISM CSS
st.markdown("""
<style>
    /* Arka Plan - Derin Uzay */
    .stApp {
        background-color: #000000;
        background-image: radial-gradient(circle at 50% 50%, #111122 0%, #000000 100%);
    }
    
    /* Tipografi */
    h1, h2, h3, h4, .stMarkdown {
        font-family: 'Segoe UI', 'Roboto', Helvetica, Arial, sans-serif;
        color: #e0e0e0;
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.3);
    }
    
    /* Yan Menü (Sidebar) - Glassmorphism */
    section[data-testid="stSidebar"] {
        background-color: rgba(10, 20, 30, 0.6);
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Butonlar */
    .stButton>button {
        background: linear-gradient(45deg, #0044cc, #0088ff);
        color: white;
        border: none;
        border-radius: 4px;
        box-shadow: 0 0 15px rgba(0, 136, 255, 0.4);
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        box-shadow: 0 0 25px rgba(0, 136, 255, 0.7);
        transform: scale(1.02);
    }

    /* Kartlar / Metrikler */
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        color: #00ffff !important;
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.5);
    }
    div[data-testid="stMetricLabel"] {
        color: #8899aa !important;
    }
    
    /* Girdiler */
    .stNumberInput input, .stSelectbox, .stSlider {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# OTURUM DURUMU YÖNETİMİ (SESSION STATE)
# ------------------------------------------------------------------------------
if 'G' not in st.session_state:
    st.session_state.G = None
if 'pos_geo' not in st.session_state:
    st.session_state.pos_geo = None # {node: (lat, lon)}
if 'last_path' not in st.session_state:
    st.session_state.last_path = None
if 'last_metrics' not in st.session_state:
    st.session_state.last_metrics = None

# ------------------------------------------------------------------------------
# YARDIMCI FONKSİYONLAR
# ------------------------------------------------------------------------------
def generate_geo_positions(G, seed=42):
    """
    Graf düğümlerini 3D Küre görünümü için sanal Enlem/Boylam koordinatlarına eşler.
    """
    # 1. 2D yerleşimi al (x, y yaklaşık -1..1 arası)
    pos_2d = nx.spring_layout(G, seed=seed, iterations=50)
    
    geo_pos = {}
    for node, (x, y) in pos_2d.items():
        # x -> Boylam [-180, 180]
        # y -> Enlem [-90, 90]
        lon = x * 160 
        lat = y * 80
        geo_pos[node] = (lat, lon)
    return geo_pos

def create_globe_fig(G, pos_geo, path=None):
    """
    Yüksek Kalite 3D Ortografik Küre (Uydu Görünümü) Oluşturur.
    Animasyon ve Renkli Düğümler içerir.
    """
    # 1. Kenar (Edge) Verilerini Hazırla
    edge_lats = []
    edge_lons = []
    
    for u, v in G.edges():
        lat0, lon0 = pos_geo[u]
        lat1, lon1 = pos_geo[v]
        edge_lats.extend([lat0, lat1, None])
        edge_lons.extend([lon0, lon1, None])
    
    # Temel Ağ
    edge_trace = go.Scattergeo(
        lat=edge_lats,
        lon=edge_lons,
        mode='lines',
        line=dict(width=0.5, color='rgba(255, 255, 255, 0.15)'), # Daha silik beyazımsı
        hoverinfo='none',
        name='Bağlantılar'
    )
    
    # 2. Vurgulanan Yol (Statik Glow)
    path_trace = None
    if path and len(path) > 1:
        p_lats, p_lons = [], []
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            p_lats.extend([pos_geo[u][0], pos_geo[v][0], None])
            p_lons.extend([pos_geo[u][1], pos_geo[v][1], None])
            
        path_trace = go.Scattergeo(
            lat=p_lats,
            lon=p_lons,
            mode='lines',
            line=dict(width=5, color='#00ffcc'), # Neon Turkuaz Glow
            opacity=0.8,
            name='En İyi Rota'
        )

    # 3. Düğümler (Uydular) - Farklı Renkler
    node_lats = []
    node_lons = []
    node_text = []
    node_colors = []
    node_sizes = []
    
    path_set = set(path) if path else set()
    
    # Renk Paleti için
    cmap = ['#FF595E', '#FFCA3A', '#8AC926', '#1982C4', '#6A4C93', '#F15BB5', '#00BBF9', '#00F5D4']
    
    for i, node in enumerate(G.nodes()):
        lat, lon = pos_geo[node]
        node_lats.append(lat)
        node_lons.append(lon)
        
        # Metadata
        d_val = G.nodes[node].get('s_ms', 0)
        node_text.append(f"<b>UYDU-{node}</b><br>Gecikme: {d_val}ms")
        
        if node in path_set:
            node_colors.append('#FFFFFF') # Yoldaki düğümler Beyaz parlasın
            node_sizes.append(12)
        else:
            # Rastgele veya ID'ye bağlı farklı renkler
            color_idx = (node * 13) % len(cmap)
            node_colors.append(cmap[color_idx])
            node_sizes.append(7)

    node_trace = go.Scattergeo(
        lat=node_lats,
        lon=node_lons,
        mode='markers',
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(width=1, color='black'),
            symbol='circle',
            opacity=0.9
        ),
        text=node_text,
        hoverinfo='text',
        name='Uydular'
    )

    data = [edge_trace, node_trace]
    if path_trace: data.append(path_trace)

    # 4. ANİMASYON (Gezgin Parçacık)
    frames = []
    if path and len(path) > 1:
        # Animasyon için bir "Gezgin" trace ekle (başlangıçta boş veya ilk noktada)
        traveler_trace = go.Scattergeo(
            lat=[pos_geo[path[0]][0]],
            lon=[pos_geo[path[0]][1]],
            mode='markers',
            marker=dict(size=20, color='yellow', symbol='star', line=dict(width=2, color='orange')),
            name='Gezgin',
            showlegend=False
        )
        data.append(traveler_trace)
        
        # Kareleri (Frames) oluştur
        traveler_idx = len(data) - 1
        for k in range(len(path)):
            curr_node = path[k]
            frames.append(go.Frame(
                data=[go.Scattergeo(
                    lat=[pos_geo[curr_node][0]],
                    lon=[pos_geo[curr_node][1]],
                    mode='markers',
                    marker=dict(size=25, color='yellow', symbol='star')
                )],
                name=f'frame{k}',
                traces=[traveler_idx] 
            ))

    # Düzen Ayarları
    layout = go.Layout(
        title="",
        showlegend=False,
        geo=dict(
            projection_type="orthographic",
            showland=True,
            showocean=True,
            showcountries=False,
            # Karanlık Dünya
            landcolor="rgb(15, 15, 20)",
            oceancolor="rgb(5, 5, 10)", 
            lakecolor="rgb(5, 5, 10)",
            coastlinecolor="rgba(255, 255, 255, 0.1)",
            bgcolor='rgba(0,0,0,0)',
            lonaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            lataxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=600,
        # Animasyon Butonları
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.1, y=0.1,
            buttons=[dict(label="▶ CANLANDIR",
                          method="animate",
                          args=[None, dict(frame=dict(duration=500, redraw=True), fromcurrent=True)])]
        )] if frames else []
    )
    
    fig = go.Figure(data=data, layout=layout, frames=frames)
    return fig

# ------------------------------------------------------------------------------
# YAN MENÜ KONTROLLERİ (SIDEBAR)
# ------------------------------------------------------------------------------
st.sidebar.markdown("## 📡 AĞ YAPILANDIRMASI")
st.sidebar.markdown("---")

topo_type = st.sidebar.selectbox("Takımyıldız Tipi", ["Rastgele Ağ (L2)", "Starlink Benzeri (Mesh)"])
num_nodes = st.sidebar.slider("Uydu Sayısı", 50, 500, 200)
link_prob = st.sidebar.slider("Bağlantı Yoğunluğu", 0.01, 1.0, 0.08)
seed_val = st.sidebar.number_input("Seed Anahtarı", value=42)

if st.sidebar.button("TAKIMYILDIZI YÖRÜNGEYE YERLEŞTİR", type="primary"):
    with st.spinner("Yörünge Parametreleri Başlatılıyor..."):
        gen = NetworkGenerator(num_nodes=num_nodes, link_prob=link_prob, seed=int(seed_val))
        gen.create_topology() 
        
        st.session_state.G = gen.G
        # Coğrafi Koordinatlara Eşle
        st.session_state.pos_geo = generate_geo_positions(gen.G, seed=int(seed_val))
        st.session_state.last_path = None
        st.session_state.last_metrics = None
        
        st.toast(f"Takımyıldız Çevrimiçi: {len(st.session_state.G.nodes())} Uydu", icon="🚀")

st.sidebar.markdown("---")
st.sidebar.info("Sistem Hazır. Rota Komutları Bekleniyor.")

# ------------------------------------------------------------------------------
# ANA PANEL (MAIN DASHBOARD)
# ------------------------------------------------------------------------------
st.title("Küresel Ağ topolojisi(3D)")
# "Güvenli Askeri..." yazısı kullanıcı isteği üzerine kaldırıldı.

col_vis, col_ctrl = st.columns([2.5, 1])

# --- GÖRSELLEŞTİRME SÜTUNU ---
with col_vis:
    if st.session_state.G is not None:
        fig = create_globe_fig(st.session_state.G, st.session_state.pos_geo, st.session_state.last_path)
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        
        # İstatistik Çubuğu (Şeffaf Cam)
        st.markdown("""
        <div style="display: flex; justify-content: space-around; background: rgba(255,255,255,0.05); padding: 15px; border-radius: 10px; border: 1px solid rgba(255,255,255,0.1);">
        """, unsafe_allow_html=True)
        
        c1, c2, c3, c4 = st.columns(4)
        n = st.session_state.G.number_of_nodes()
        e = st.session_state.G.number_of_edges()
        avg_deg = 2 * e / n if n > 0 else 0
        density = nx.density(st.session_state.G) * 100
        
        c1.metric("Aktif Uydular", n)
        c2.metric("Bağlantılar", e)
        c3.metric("Ort. Komşu", f"{avg_deg:.1f}")
        c4.metric("Ağ Yoğunluğu", f"%{density:.2f}")
        
    else:
        st.warning("⚠️ TAKIMYILDIZ TESPİT EDİLEMEDİ. YAN MENÜDEN KURULUMU BAŞLATIN.")
        st.image("https://images.unsplash.com/photo-1451187580459-43490279c0fa?q=80&w=2072&auto=format&fit=crop", caption="Sistem Çevrimdışı", use_column_width=True)

# --- KONTROLLER / ALGORİTMA SÜTUNU ---
with col_ctrl:
    st.markdown("### 🎯 HEDEFLEME SİSTEMİ")
    
    if st.session_state.G is not None:
        all_nodes = list(st.session_state.G.nodes())
        min_n, max_n = min(all_nodes), max(all_nodes)
        
        # Kaynak / Hedef Seçiciler
        with st.container():
            col_s, col_d = st.columns(2)
            with col_s:
                source_node = st.number_input("KAYNAK ID", min_value=min_n, max_value=max_n, value=min_n)
                st.caption("Gönderici Uydu")
            with col_d:
                dest_node = st.number_input("HEDEF ID", min_value=min_n, max_value=max_n, value=max_n)
                st.caption("Alıcı Uydu")
        
        demand_req = st.slider("Bant Genişliği (Mbps)", 10, 1000, 100)
        
        st.markdown("### ⚖️ ÖNCELİK AĞIRLIKLARI")
        w_delay = st.slider("Gecikme Önceliği (Delay)", 0.0, 1.0, 0.33)
        w_rel = st.slider("Güvenilirlik Önceliği (Rel)", 0.0, 1.0, 0.33)
        w_res = st.slider("Maliyet Önceliği (Res)", 0.0, 1.0, 0.33)
        
        st.markdown("---")
        algo_choice = st.radio("ROTA PROTOKOLÜ", ["ACO (Karınca Kolonisi)", "GA (Genetik Algoritma)", "RL (Pekiştirmeli Öğrenme)"], horizontal=True)
        
        if st.button("EN İYİ ROTAYI HESAPLA", type="primary"):
            with st.spinner("Yörünge Hesaplamaları Yapılıyor..."):
                start_t = time.time()
                best_path = None
                best_val = 0
                algo_name = "Bilinmiyor"
                
                # Algoritma Seçimi
                if "ACO" in algo_choice:
                    aco = AntColonyOptimization(
                        st.session_state.G, num_ants=25, generations=25,
                        w_delay=w_delay, w_reliability=w_rel, w_resource=w_res
                    )
                    best_path, best_val = aco.run(source_node, dest_node, demand_mbps=demand_req)
                    algo_name = "ACO Sürü Zekası"
                    
                elif "GA" in algo_choice: # GA
                    ga = GeneticAlgorithm(
                        st.session_state.G, population_size=30, generations=30,
                        w_delay=w_delay, w_reliability=w_rel, w_resource=w_res
                    )
                    best_path, best_val = ga.run(source_node, dest_node, demand=demand_req)
                    algo_name = "Genetik Evrim"

                elif "RL" in algo_choice: # RL
                     rl = QLearningAlgorithm(
                        st.session_state.G, episodes=500, # Web hızı için düşük episod
                        w_delay=w_delay, w_reliability=w_rel, w_resource=w_res
                     )
                     best_path, best_val = rl.run(source_node, dest_node, demand_bw=demand_req)
                     algo_name = "Q-Learning YZ"
                
                dur = time.time() - start_t
                
                if best_path:
                    st.session_state.last_path = best_path
                    
                    # Metrikleri Hesapla
                    calc = CostCalculator(st.session_state.G, 1,1,1) # Ağırlıklar ham metrik için önemsiz
                    d, r_cost, res_cost = calc.calculate_path_metrics(best_path)
                    total_rel = math.exp(-r_cost)
                    
                    st.session_state.last_metrics = {
                        "algo": algo_name,
                        "cost": best_val,
                        "time": dur,
                        "delay": d,
                        "reliability": total_rel
                    }
                    st.success("BAĞLANTI KURULDU")
                else:
                    st.error("ROTA HATASI: Uygun yol bulunamadı.")
                    st.session_state.last_path = None

        # SONUÇ PANELİ
        if st.session_state.last_path:
            m = st.session_state.last_metrics
            st.markdown("### 📊 TELEMETRİ VERİLERİ")
            
            st.info(f"Protokol: {m['algo']}")
            st.write(f"**Hesaplama Süresi:** {m['time']:.4f}sn")
            
            c_r1, c_r2 = st.columns(2)
            c_r1.metric("Toplam Gecikme", f"{m['delay']:.1f} ms")
            c_r2.metric("Güvenilirlik", f"{m['reliability']:.4f}")
            
            with st.expander("Atlama Dizisini Görüntüle (Hop Sequence)"):
                st.code(" -> ".join(map(str, st.session_state.last_path)))

