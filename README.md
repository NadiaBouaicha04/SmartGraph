# SmartGraph

### Système de Recherche Sémantique Agricole — Projet GORT

> Posez vos questions en français ou en anglais et obtenez des réponses expertes issues de données agricoles hétérogènes : données IoT, images satellite Sentinel-2, logs météorologiques et base de connaissances AgriQA.

---

## Présentation

**SmartGraph** est un système de recherche sémantique agricole développé dans le cadre du **Projet GORT** à 3il Ingénieurs (filière Big Data & Data Science, 2025–2026).

Il combine un **graphe de connaissances Neo4j** (23 005 nœuds, 37 915 relations), des **embeddings multilingues** (MiniLM-L12-v2, 50+ langues) et une architecture **GraphRAG** pour répondre à des questions en langage naturel sur des données agricoles hétérogènes.

### Fonctionnalités clés

- **Recherche sémantique** en français et en anglais (50+ langues)
- **Identification automatique** de la culture, zone géographique, saison et année
- **Réponses expertes** issues de la base AgriQA (9 324 Q&A)
- **Images satellite** Sentinel-2 contextuelles (816 images)
- **Graphe interactif** Neo4j visualisé avec PyVis
- **Temps de réponse < 3 secondes** après chargement initial

---

## Architecture

```
Question utilisateur
│
▼
┌─────────────────────┐
│ Sentence-Trans. │ → Vecteur 384 dimensions (MiniLM-L12-v2)
└─────────────────────┘
│
▼
┌─────────────────────────────────────────────────────┐
│ GraphRAG Engine │
│ ┌──────────────┐ ┌──────────────┐ ┌───────────┐ │
│ │ Similarité │ │ Requête │ │ Images │ │
│ │ AgriQA (Q&A) │ │ Cypher │ │ Sentinel-2│ │
│ └──────────────┘ └──────────────┘ └───────────┘ │
└─────────────────────────────────────────────────────┘
│
▼
┌─────────────────────┐
│ Neo4j Knowledge │ → 23 005 nœuds | 37 915 relations
│ Graph │ → AGROVOC (FAO) + SOSA/SSN (W3C)
└─────────────────────┘
│
▼
┌─────────────────────┐
│ Interface Streamlit│ → Réponses + Images + Graphe + Cypher
└─────────────────────┘
```

---

## Prérequis

| Logiciel       | Version                 | Lien                                              |
| -------------- | ----------------------- | ------------------------------------------------- |
| Python         | 3.12+                   | [python.org](https://www.python.org/downloads/)   |
| Anaconda       | récent                  | [anaconda.com](https://www.anaconda.com/download) |
| Neo4j Desktop  | 5.x                     | [neo4j.com/download](https://neo4j.com/download/) |
| Navigateur web | Chrome / Firefox / Edge | —                                                 |

---

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/<votre-username>/SmartGraph.git
cd SmartGraph
```

### 2. Créer l'environnement conda

```bash
conda create -n smartgraph python=3.12
conda activate smartgraph
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Télécharger les datasets

Lancer le notebook `SmartGraphNotebook.ipynb` dans Jupyter pour télécharger et préparer automatiquement les données depuis HuggingFace et Kaggle.

```bash
jupyter notebook SmartGraphNotebook.ipynb
```

> Les fichiers CSV et images Sentinel-2 ne sont **pas inclus** dans le dépôt (trop lourds). Ils sont générés par le notebook.

### 5. Configurer Neo4j

1. Ouvrir **Neo4j Desktop**
2. Créer une base de données nommée `SmartGraph-DB`
3. Mot de passe : `smartgraph123`
4. Lancer la base (bouton **Start**)
5. Le notebook chargera automatiquement les nœuds et relations via Cypher

---

## Configuration

Les chemins principaux sont définis en haut du fichier `app-SmartGraph.py` :

```python
OUTPUT = r"C:\SmartGraph\graphe" # Dossier des embeddings .pkl
IMG_DIR = r"C:\SmartGraph\datalake\raw\sentinel_images\extracted" # Images satellite
```

Adaptez ces chemins selon votre système si nécessaire.

**Connexion Neo4j** (dans `app-SmartGraph.py`) :

```python
GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "smartgraph123"))
```

---

## Lancer l'application

```bash
# 1. Activer l'environnement
conda activate smartgraph

# 2. S'assurer que Neo4j Desktop est lancé

# 3. Lancer Streamlit
cd C:\SmartGraph\scripts
python -m streamlit run app-SmartGraph.py

# 4. Ouvrir dans le navigateur
# http://localhost:8501
```

---

## Structure du projet

```
SmartGraph/
│
├── app-SmartGraph.py # Application Streamlit principale
├── SmartGraphNotebook.ipynb # Pipeline complet (données → embeddings)
├── requirements.txt # Dépendances Python
├── .gitignore
├── README.md
│
├── datalake/
│ ├── raw/ # Données brutes (non versionnées)
│ │ ├── iot_agriculture/
│ │ ├── karnataka/
│ │ ├── cropnet/
│ │ ├── agriqa/
│ │ ├── sentinel_images/ # 816 images JPG (non versionnées)
│ │ └── weather/
│ ├── processed/ # CSV nettoyés (non versionnés)
│ └── metadata/ # Index et logs
│
└── graphe/
├── embeddings_questions.pkl # 9 324 vecteurs AgriQA (non versionné)
├── embeddings_cultures.pkl # 25 vecteurs cultures (non versionné)
├── embeddings_meteo.pkl # 12 744 vecteurs météo (non versionné)
└── embeddings_images.pkl # 816 vecteurs images (non versionné)
```

---

## Datasets

| #   | Dataset         | Source                  | Volume         | Rôle                              |
| --- | --------------- | ----------------------- | -------------- | --------------------------------- |
| 1   | IoT Agriculture | HuggingFace             | 30 000 lignes  | Capteurs IoT sur plantes          |
| 2   | Karnataka Inde  | Kaggle                  | 3 158 lignes   | Données agricoles 2004–2019       |
| 3   | CropNet USDA    | HuggingFace / Microsoft | 27 660 lignes  | Statistiques USDA 2016–2022       |
| 4   | AgriQA          | HuggingFace             | 9 324 Q&A      | Base questions-réponses agricoles |
| 5   | Sentinel-2 ESA  | HuggingFace             | 816 images JPG | Photos satellite 224×224 px       |
| 6   | WRF-HRRR NOAA   | HuggingFace             | 12 744 lignes  | Données météo agrégées            |

---

## Ontologies

| Ontologie                                   | Organisation | Usage                                         |
| ------------------------------------------- | ------------ | --------------------------------------------- |
| [AGROVOC](https://aims.fao.org/agrovoc)     | FAO (ONU)    | 11 cultures, 7 saisons, 6 types de sol mappés |
| [SOSA/SSN](https://www.w3.org/TR/vocab-ssn) | W3C          | 6 capteurs IoT, 11 propriétés observables     |

---

---

## Références

- [CropNet — Microsoft](https://github.com/microsoft/CropNet)
- [Sentinel-2 — ESA Copernicus](https://sentinel.esa.int)
- [AgriQA — HuggingFace](https://huggingface.co/datasets/Dhivs/Agriculture_QA_Dataset)
- [AGROVOC — FAO](https://aims.fao.org/agrovoc)
- [SOSA/SSN — W3C](https://www.w3.org/TR/vocab-ssn)
- [Neo4j Documentation](https://neo4j.com/docs)
- [Sentence-Transformers](https://sbert.net)

---

_SmartGraph — Projet GORT | 2025–2026_
