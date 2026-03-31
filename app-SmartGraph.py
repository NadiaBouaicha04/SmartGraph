import streamlit as st
from sentence_transformers import SentenceTransformer, util
from neo4j import GraphDatabase
from deep_translator import GoogleTranslator
import pickle, os, re, base64
from PIL import Image as PILImage
from pyvis.network import Network

# ══════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════
st.set_page_config(
    page_title = "SmartGraph — Recherche Agricole",
    page_icon  = "🌾",
    layout     = "wide"
)

OUTPUT  = r"C:\SmartGraph\graphe"
IMG_DIR = r"C:\SmartGraph\datalake\raw\sentinel_images\extracted"

ETAT_CODES = {
    "Iowa": "IA", "Texas": "TX", "Florida": "FL",
    "North Dakota": "ND", "California": "CA",
}
ETAT_NOMS = {v: k for k, v in ETAT_CODES.items()}

CULTURE_FR = {
    "Corn"       : "Maïs",
    "Cotton"     : "Coton",
    "Soybeans"   : "Soja",
    "WinterWheat": "Blé d'hiver",
    "Rice"       : "Riz",
    "Coconut"    : "Noix de coco",
    "Coffee"     : "Café",
    "Sugarcane"  : "Canne à sucre",
    "Cassava"    : "Manioc",
    "Banana"     : "Banane",
    "Potato"     : "Pomme de terre",
    "Tomate"     : "Tomate",
    "Oignon"     : "Oignon",
    "Haricot"    : "Haricot",
    "Sorgho"     : "Sorgho",
    "Millet"     : "Millet",
    "Arachide"   : "Arachide",
}

SAISON_FR = {
    "ETE"       : "Été",
    "HIVER"     : "Hiver",
    "PRINTEMPS" : "Printemps",
    "AUTOMNE"   : "Automne",
}

# ══════════════════════════════════════════
# FOND
# ══════════════════════════════════════════
def get_bg_style():
    for f in ["IA_19057_DES_MOINES_2020_ETE.jpg",
              "IA_19001_ADAIR_2020_ETE.jpg"]:
        chemin = os.path.join(IMG_DIR, f)
        if os.path.exists(chemin):
            with open(chemin, "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode()
            return f"""
            background-image: linear-gradient(rgba(10,40,15,0.85),rgba(10,40,15,0.85)),
            url("data:image/jpg;base64,{b64}");
            background-size: cover; background-position: center;
            background-attachment: fixed;
            """
    return "background: linear-gradient(135deg,#0a280f 0%,#1b4d22 40%,#0d3515 100%);"

st.markdown(f"""
<style>
    .stApp {{ {get_bg_style()} }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    section[data-testid="stSidebar"] {{
        background: rgba(10,40,15,0.95) !important;
        border-right: 1px solid #2e7d32;
    }}
    section[data-testid="stSidebar"] * {{ color: #c8e6c9 !important; }}
    .block-container {{ padding-top: 1rem; }}
    .main-title {{
        font-size: 3rem; font-weight: 900; color: #a5d6a7;
        text-align: center; padding: 30px 0 5px 0;
        text-shadow: 2px 2px 8px rgba(0,0,0,0.8); letter-spacing: 2px;
    }}
    .sub-title {{
        font-size: 1.1rem; color: #81c784; text-align: center;
        margin-bottom: 30px; text-shadow: 1px 1px 4px rgba(0,0,0,0.6);
    }}
    .stTextInput input {{
        background: rgba(255,255,255,0.1) !important;
        border: 2px solid #4caf50 !important;
        border-radius: 25px !important; color: white !important;
        font-size: 1.1rem !important; padding: 12px 20px !important;
    }}
    .stTextInput input::placeholder {{ color: #a5d6a7 !important; }}
    .stButton button {{
        background: linear-gradient(135deg,#2e7d32,#4caf50) !important;
        color: white !important; border: none !important;
        border-radius: 25px !important; padding: 10px 28px !important;
        font-weight: bold !important; font-size: 1rem !important;
        box-shadow: 0 4px 15px rgba(76,175,80,0.3) !important;
    }}
    .stButton button:hover {{
        background: linear-gradient(135deg,#1b5e20,#388e3c) !important;
        transform: translateY(-2px) !important;
    }}
    .culture-banner {{
        background: rgba(46,125,50,0.6); backdrop-filter: blur(10px);
        color: #e8f5e9; padding: 15px 20px; border-radius: 12px;
        margin-bottom: 10px; font-size: 1rem;
        border: 1px solid rgba(76,175,80,0.4);
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }}
    .detection-bar {{
        color: #81c784; font-size: 0.82rem;
        margin-bottom: 15px; padding-left: 5px;
    }}
    .reponse-card {{
        background: rgba(27,77,34,0.7); backdrop-filter: blur(8px);
        color: #e8f5e9; padding: 15px; border-radius: 12px;
        margin: 10px 0; border-left: 4px solid #4caf50;
        border: 1px solid rgba(76,175,80,0.3);
    }}
    .reponse-question {{
        color: #a5d6a7; font-weight: bold;
        font-size: 0.95rem; margin-bottom: 8px;
    }}
    .reponse-texte {{
        color: #c8e6c9; font-size: 0.9rem;
        line-height: 1.6; margin-bottom: 10px;
    }}
    .score-badge {{
        background: rgba(76,175,80,0.3); color: #a5d6a7;
        padding: 3px 10px; border-radius: 12px;
        font-size: 0.8rem; font-weight: bold;
        border: 1px solid #4caf50;
    }}
    .section-title {{
        font-size: 1.1rem; font-weight: bold; color: #a5d6a7;
        border-bottom: 2px solid #4caf50; padding-bottom: 6px;
        margin: 15px 0 12px 0;
        text-shadow: 1px 1px 4px rgba(0,0,0,0.5);
    }}
    .stMarkdown, .stMarkdown p, label {{ color: #c8e6c9 !important; }}
    .stAlert {{
        background: rgba(46,125,50,0.5) !important;
        border: 1px solid #4caf50 !important;
        color: #e8f5e9 !important; border-radius: 10px !important;
    }}
    hr {{ border-color: rgba(76,175,80,0.3) !important; }}
    [data-testid="metric-container"] {{
        background: rgba(46,125,50,0.3) !important;
        border: 1px solid rgba(76,175,80,0.3) !important;
        border-radius: 8px !important; padding: 10px !important;
    }}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════
# TRADUCTION — toujours en français
# ══════════════════════════════════════════
@st.cache_data(show_spinner=False)
def traduire_fr(texte):
    if not texte or not texte.strip():
        return texte
    try:
        return GoogleTranslator(source='auto', target='fr').translate(str(texte)[:500])
    except:
        return texte

# ══════════════════════════════════════════
# CHARGEMENT
# ══════════════════════════════════════════
@st.cache_resource
def charger_modele():
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

@st.cache_resource
def charger_driver():
    return GraphDatabase.driver("bolt://localhost:7687",
                                auth=("neo4j", "smartgraph123"))

@st.cache_data
def charger_embeddings():
    noms = ["embeddings_questions", "embeddings_cultures",
            "embeddings_meteo", "embeddings_images"]
    res = []
    for n in noms:
        with open(os.path.join(OUTPUT, f"{n}.pkl"), "rb") as f:
            res.append(pickle.load(f))
    return res

# ══════════════════════════════════════════
# EXTRACTION PARAMÈTRES
# ══════════════════════════════════════════
def extraire_parametres(question):
    q = question.lower()

    etats_map = {
        "iowa": "IA", "texas": "TX", "florida": "FL",
        "north dakota": "ND", "california": "CA",
        "californie": "CA", "floride": "FL", "dakota": "ND",
    }
    etat_detecte = None
    for nom, code in etats_map.items():
        if nom in q:
            etat_detecte = code
            break

    saisons_map = {
        "printemps": "PRINTEMPS", "spring": "PRINTEMPS",
        "été": "ETE", "ete": "ETE", "summer": "ETE",
        "automne": "AUTOMNE", "autumn": "AUTOMNE", "fall": "AUTOMNE",
        "hiver": "HIVER", "winter": "HIVER",
    }
    saison_detectee = None
    for mot, saison in saisons_map.items():
        if mot in q:
            saison_detectee = saison
            break

    annees = re.findall(r'\b(201[6-9]|202[0-2])\b', q)
    annee_detectee = int(annees[0]) if annees else None

    cultures_map = {
        "maïs": "Corn", "mais": "Corn", "corn": "Corn", "maize": "Corn",
        "coton": "Cotton", "cotton": "Cotton",
        "soja": "Soybeans", "soy": "Soybeans", "soybean": "Soybeans",
        "blé": "WinterWheat", "ble": "WinterWheat", "wheat": "WinterWheat",
        "riz": "Rice", "rice": "Rice",
        "coconut": "Coconut", "noix de coco": "Coconut",
        "café": "Coffee", "coffee": "Coffee",
        "potato": "Potato", "pomme de terre": "Potato",
        "tomato": "Tomate", "tomate": "Tomate",
        "banana": "Banana", "banane": "Banana",
        "cassava": "Cassava", "manioc": "Cassava",
        "sugarcane": "Sugarcane", "canne": "Sugarcane",
    }
    culture_detectee = None
    for mot, culture in cultures_map.items():
        if mot in q:
            culture_detectee = culture
            break

    return {
        "etat": etat_detecte, "saison": saison_detectee,
        "annee": annee_detectee, "culture": culture_detectee,
    }

# ══════════════════════════════════════════
# GRAPHE PYVIS — corrigé
# ══════════════════════════════════════════
def creer_graphe(culture, etat_code, saison, annee, driver):
    net = Network(height="420px", width="100%",
                  bgcolor="#0a1f0d", font_color="white", directed=True)
    net.set_options("""
    var options = {
        "nodes": {"borderWidth": 2, "size": 28,
                  "font": {"size": 14, "color": "white"}},
        "edges": {
            "arrows": {"to": {"enabled": true, "scaleFactor": 0.8}},
            "color": {"color": "#81C784"},
            "font": {"size": 10, "color": "#A5D6A7", "align": "middle"},
            "smooth": {"type": "curvedCW", "roundness": 0.2}
        },
        "physics": {"enabled": true,
                    "stabilization": {"iterations": 150}}
    }
    """)

    noeuds_ajoutes = set()

    def ajouter_noeud(nid, label, color, size, title):
        if nid not in noeuds_ajoutes:
            net.add_node(nid, label=label, color=color,
                        size=size, title=title)
            noeuds_ajoutes.add(nid)

    with driver.session() as session:

        # 1. Nœud Culture central
        culture_fr = CULTURE_FR.get(culture, culture)
        ajouter_noeud(f"C_{culture}", culture_fr,
                     "#4CAF50", 38, f" Culture : {culture_fr}")

        # 2. Régions liées à la culture
        result = session.run("""
            MATCH (c:Culture {nom: $culture})-[:A_PRODUIT_DANS]->(r:Region)
            RETURN r.nom AS nom LIMIT 4
        """, culture=culture)
        regions_ajoutees = []
        for r in result:
            nid = f"R_{r['nom']}"
            ajouter_noeud(nid, r['nom'][:12], "#2196F3", 25,
                         f" Région : {r['nom']}")
            net.add_edge(f"C_{culture}", nid,
                        label="produit dans", color="#81C784")
            regions_ajoutees.append(r['nom'])

        # 3. Nœud Région de l'état identifié
        region_etat = {
            "IA": "IOWA", "TX": "TEXAS", "FL": "FLORIDA",
            "ND": "NORTH DAKOTA", "CA": "CALIFORNIA"
        }.get(etat_code, etat_code)

        nid_region = f"R_{region_etat}"
        if nid_region not in noeuds_ajoutes:
            ajouter_noeud(nid_region, region_etat[:12], "#2196F3", 25,
                         f" Région : {region_etat}")
            net.add_edge(f"C_{culture}", nid_region,
                        label="produit dans", color="#81C784")

        # 4. Nœuds Météo — reliés à la région de l'état
        result = session.run("""
            MATCH (m:Meteo)
            WHERE m.etat_code = $etat
            AND m.saison = $saison AND m.annee = $annee
            RETURN m.county AS county, m.temp_moy AS temp,
                   m.precipitation AS pluie LIMIT 3
        """, etat=etat_code, saison=saison, annee=annee)

        for r in result:
            nid = f"M_{r['county']}"
            temp = round(r['temp'], 1) if r['temp'] else "N/A"
            pluie = round(r['pluie'], 0) if r['pluie'] else "N/A"
            ajouter_noeud(
                nid,
                f"🌡️ {r['county'][:8]}",
                "#FF9800", 22,
                f" Météo : {r['county']}\n"
                f"Temp : {temp}°C\n"
                f"Pluie : {pluie} mm\n"
                f"Saison : {SAISON_FR.get(saison, saison)} {annee}"
            )
            # Relier météo → région de l'état
            net.add_edge(nid_region, nid,
                        label="mesure", color="#FFB74D")

        # 5. Nœuds Images — reliés à la culture
        result = session.run("""
            MATCH (i:Image)
            WHERE i.etat_code = $etat
            AND i.saison = $saison AND i.annee = $annee
            RETURN i.nom AS nom, i.county AS county LIMIT 3
        """, etat=etat_code, saison=saison, annee=annee)

        for r in result:
            nid = f"I_{r['county']}"
            ajouter_noeud(
                nid,
                f"🛰️ {r['county'][:8]}",
                "#9C27B0", 22,
                f"🛰️ Image Sentinel-2\n"
                f"Comté : {r['county']}\n"
                f"Fichier : {r['nom']}"
            )
            net.add_edge(f"C_{culture}", nid,
                        label="satellite", color="#CE93D8")

        # 6. Nœud Année
        result = session.run("""
            MATCH (a:Annee {valeur: $annee})
            RETURN a.valeur AS valeur
        """, annee=annee)
        for r in result:
            nid = f"A_{r['valeur']}"
            ajouter_noeud(nid, str(r['valeur']), "#F44336", 20,
                         f" Année : {r['valeur']}")
            net.add_edge(f"C_{culture}", nid,
                        label="en année", color="#EF9A9A")

    graphe_path = os.path.join(OUTPUT, "graphe_temp.html")
    net.save_graph(graphe_path)
    with open(graphe_path, "r", encoding="utf-8") as f:
        return f.read()

# ══════════════════════════════════════════
# REQUÊTE CYPHER
# ══════════════════════════════════════════
def generer_cypher(culture, etat_code, saison, annee):
    etat_nom = ETAT_NOMS.get(etat_code, etat_code)
    saison_fr = SAISON_FR.get(saison, saison)
    culture_fr = CULTURE_FR.get(culture, culture)
    return f"""// Requête générée automatiquement par SmartGraph
// Culture : {culture_fr} | Zone : {etat_nom} | Saison : {saison_fr} {annee}

MATCH (c:Culture {{nom: "{culture}"}})
OPTIONAL MATCH (c)-[:A_PRODUIT_DANS]->(r:Region)
OPTIONAL MATCH (m:Meteo)-[:MESURE_DANS]->(r)
    WHERE m.etat_code = "{etat_code}"
    AND m.saison = "{saison}"
    AND m.annee = {annee}
OPTIONAL MATCH (i:Image)
    WHERE i.etat_code = "{etat_code}"
    AND i.saison = "{saison}"
    AND i.annee = {annee}
RETURN c, r, m, i
LIMIT 50"""

# ══════════════════════════════════════════
# RECHERCHE GRAPHRAG
# ══════════════════════════════════════════
def recherche_graphrag(question, model, data_q, data_c,
                       data_m, data_i, driver):
    vecteur = model.encode(question)
    params  = extraire_parametres(question)

    # ── Culture
    if params['culture']:
        culture = params['culture']
        score_c = 1.0
    else:
        sims_c  = util.cos_sim(vecteur, data_c['embeddings'])[0]
        top_c   = sims_c.argsort(descending=True)[0]
        culture = data_c['noms'][top_c]
        score_c = round(sims_c[top_c].item(), 3)

    # ── État / Saison / Année
    if params['etat'] and params['saison'] and params['annee']:
        etat_code = params['etat']
        saison    = params['saison']
        annee     = params['annee']
    else:
        sims_m   = util.cos_sim(vecteur, data_m['embeddings'])[0]
        top_m    = sims_m.argsort(descending=True)[0]
        etat_nom = data_m['etats'][top_m]
        etat_code = params['etat']   or ETAT_CODES.get(etat_nom, "IA")
        saison    = params['saison'] or data_m['saisons'][top_m]
        annee     = params['annee']  or data_m['annees'][top_m]

    # ── Réponses AgriQA → toutes traduites en français
    sims_q = util.cos_sim(vecteur, data_q['embeddings'])[0]
    top_q  = sims_q.argsort(descending=True)[:3]
    reponses = []
    for idx in top_q:
        score = sims_q[idx].item()
        if score > 0.3:
            reponses.append({
                "question_fr": traduire_fr(data_q['questions'][idx]),
                "reponse_fr" : traduire_fr(data_q['reponses'][idx][:400]),
                "score"      : round(score, 3)
            })

    # ── Images
    sims_i = util.cos_sim(vecteur, data_i['embeddings'])[0]
    top_i  = sims_i.argsort(descending=True)[:4]
    images_res = []
    for idx in top_i:
        score = sims_i[idx].item()
        if score > 0.35:
            images_res.append({
                "nom"   : data_i['noms'][idx],
                "etat"  : data_i['etats'][idx],
                "annee" : data_i['annees'][idx],
                "saison": data_i['saisons'][idx],
                "score" : round(score, 3)
            })

    return {
        "culture"  : culture,
        "culture_fr": CULTURE_FR.get(culture, culture),
        "score_c"  : score_c,
        "etat"     : etat_code,
        "etat_nom" : ETAT_NOMS.get(etat_code, etat_code),
        "saison"   : saison,
        "saison_fr": SAISON_FR.get(saison, saison),
        "annee"    : annee,
        "reponses" : reponses,
        "images"   : images_res,
        "cypher"   : generer_cypher(culture, etat_code, saison, annee),
        "detection": {
            "culture": params['culture'] is not None,
            "etat"   : params['etat'] is not None,
            "saison" : params['saison'] is not None,
            "annee"  : params['annee'] is not None,
        }
    }

# ══════════════════════════════════════════
# INTERFACE
# ══════════════════════════════════════════
st.markdown('<div class="main-title">🌾 SmartGraph</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Système de recherche sémantique agricole — Projet GORT</div>',
    unsafe_allow_html=True)

with st.spinner(" Chargement du système..."):
    model  = charger_modele()
    driver = charger_driver()
    data_q, data_c, data_m, data_i = charger_embeddings()

# ── Recherche
col_input, col_btn = st.columns([5, 1])
with col_input:
    question = st.text_input("", placeholder="🔍 Posez votre question en français ou en anglais...",
                             label_visibility="collapsed")
with col_btn:
    chercher = st.button("🔍 Rechercher", use_container_width=True)

# ── Exemples
st.markdown('<p style="color:#a5d6a7;font-weight:bold;margin-top:10px;">💡 Exemples de questions :</p>',
            unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
ex1 = c1.button(" Température maïs Iowa")
ex2 = c2.button(" Coton et eau Texas")
ex3 = c3.button(" Cultures hiver Dakota")
ex4 = c4.button(" Irrigation Californie")

if ex1: question = "Quelle est la température idéale pour cultiver le maïs en Iowa ?"
if ex2: question = "De combien d'eau a besoin le coton au Texas ?"
if ex3: question = "Quelles cultures poussent bien en hiver au North Dakota ?"
if ex4: question = "Quelles cultures ont besoin d'irrigation en Californie ?"

# ── Résultats
if (chercher or ex1 or ex2 or ex3 or ex4) and question:

    with st.spinner(" Analyse sémantique en cours..."):
        res = recherche_graphrag(
            question, model, data_q, data_c, data_m, data_i, driver)

    st.success(f" Résultats pour : **{question}**")
    st.markdown("---")

    # Bannière
    culture_affichee = res['culture_fr']
    score_affiche = res['score_c']
    if not res['detection']['culture'] and score_affiche < 0.5:
        culture_affichee += " ⚠️ (non détectée avec certitude)"

    st.markdown(f"""
    <div class="culture-banner">
         <b>Culture :</b> {culture_affichee}
        &nbsp;&nbsp;|&nbsp;&nbsp;
         <b>Zone :</b> {res['etat_nom']}
        &nbsp;&nbsp;|&nbsp;&nbsp;
         <b>Saison :</b> {res['saison_fr']} {res['annee']}
        &nbsp;&nbsp;|&nbsp;&nbsp;
         <b>Score :</b> {score_affiche}
    </div>
    """, unsafe_allow_html=True)

    # Indicateurs de détection
    det = res['detection']
    indicateurs = []
    indicateurs.append("🎯 Culture détectée" if det['culture'] else "🤖 Culture par IA")
    if det['etat']:    indicateurs.append("🎯 État détecté")
    if det['saison']:  indicateurs.append("🎯 Saison détectée")
    if det['annee']:   indicateurs.append("🎯 Année détectée")
    st.markdown(
        f'<div class="detection-bar">{"  |  ".join(indicateurs)}</div>',
        unsafe_allow_html=True)

    # Réponses + Images
    col_rep, col_img = st.columns([1, 1])

    with col_rep:
        st.markdown('<div class="section-title"> Réponses Expertes</div>',
                   unsafe_allow_html=True)
        if res['reponses']:
            for r in res['reponses']:
                st.markdown(f"""
                <div class="reponse-card">
                    <div class="reponse-question">❓ {r['question_fr']}</div>
                    <div class="reponse-texte">{r['reponse_fr']}</div>
                    <span class="score-badge"> Similarité : {r['score']}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Aucune réponse experte trouvée.")

    with col_img:
        st.markdown('<div class="section-title">🛰️ Images Satellite Sentinel-2</div>',
                   unsafe_allow_html=True)
        if res['images']:
            cols_img = st.columns(2)
            for i, img_info in enumerate(res['images'][:4]):
                chemin = os.path.join(IMG_DIR, img_info['nom'])
                with cols_img[i % 2]:
                    if os.path.exists(chemin):
                        img = PILImage.open(chemin)
                        saison_fr = SAISON_FR.get(img_info['saison'], img_info['saison'])
                        st.image(img,
                                caption=f"{img_info['etat']} — {saison_fr} {img_info['annee']} | Score : {img_info['score']}",
                                use_container_width=True)
                    else:
                        st.warning("Image non trouvée")
        else:
            st.info("Aucune image satellite pertinente.")

    # Graphe
    st.markdown('<div class="section-title"> Graphe de Connaissances Neo4j</div>',
               unsafe_allow_html=True)
    try:
        graphe_html = creer_graphe(
            res['culture'], res['etat'],
            res['saison'], res['annee'], driver)
        st.components.v1.html(graphe_html, height=440)
    except Exception as e:
        st.warning(f"Graphe non disponible : {e}")

    # Cypher
    st.markdown('<div class="section-title">🔗 Requête Cypher Générée</div>',
               unsafe_allow_html=True)
    st.code(res['cypher'], language="cypher")

# ── Sidebar
with st.sidebar:
    st.markdown("## 🌾 SmartGraph")
    st.markdown("---")
    with driver.session() as session:
        nb_n = session.run("MATCH (n) RETURN count(n) AS nb").single()['nb']
        nb_r = session.run("MATCH ()-[r]->() RETURN count(r) AS nb").single()['nb']
    st.metric(" Nœuds", f"{nb_n:,}")
    st.metric(" Relations", f"{nb_r:,}")
    st.markdown("---")
    st.markdown("### 🗄️ Datasets")
    st.markdown("""
    - 🌱 IoT Agriculture (30K)
    - 🌏 Karnataka Inde (3K)
    - 🌽 CropNet USDA (27K)
    - 📝 AgriQA (9.3K Q&A)
    - 🛰️ Sentinel-2 (816 images)
    - 🌦️ WRF-HRRR (12.7K)
    """)
    st.markdown("---")
    st.markdown("### 🔗 Ontologies")
    st.markdown("""
    -  AGROVOC (FAO)
    -  SOSA/SSN (W3C)
    """)
    st.markdown("---")
    st.markdown("### 🤖 Modèle IA")
    st.markdown("""
    `paraphrase-multilingual-MiniLM-L12-v2`
    -  50 langues
    -  Français + Anglais
    """)
    st.markdown("---")
    st.markdown("### 💡 Exemples de questions")
    st.markdown("""
    - Comment améliorer la fertilité du sol ?
    - Quelles cultures résistent à la sécheresse ?
    - Quel impact de la chaleur sur le blé ?
    - Images satellite Iowa été 2020
    - Comment prévenir les maladies des cultures ?
    - Conditions de culture du café tropical
    - Méthodes de lutte contre le manioc
    - Culture du riz en saison des pluies
    """)