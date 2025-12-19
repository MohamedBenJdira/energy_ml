"""
Generate a comprehensive PDF presentation for the NILM project
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Table,
    TableStyle,
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib import colors
from datetime import datetime


def create_presentation_pdf():
    """Create a comprehensive PDF presentation of the NILM project"""

    filename = f"NILM_Project_Presentation_{datetime.now().strftime('%Y%m%d')}.pdf"
    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=18,
    )

    # Container for the 'Flowable' objects
    elements = []

    # Define styles
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Heading1"],
        fontSize=24,
        textColor=colors.HexColor("#1f77b4"),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    )

    heading1_style = ParagraphStyle(
        "CustomHeading1",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#2c3e50"),
        spaceAfter=12,
        spaceBefore=12,
        fontName="Helvetica-Bold",
    )

    heading2_style = ParagraphStyle(
        "CustomHeading2",
        parent=styles["Heading2"],
        fontSize=14,
        textColor=colors.HexColor("#34495e"),
        spaceAfter=10,
        fontName="Helvetica-Bold",
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["BodyText"],
        fontSize=11,
        alignment=TA_JUSTIFY,
        spaceAfter=12,
    )

    # Title Page
    elements.append(Spacer(1, 2 * inch))
    elements.append(
        Paragraph("⚡ Désagrégation d'Énergie Non Intrusive (NILM)", title_style)
    )
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(
        Paragraph("Apprentissage Automatique & Apprentissage Fédéré", heading2_style)
    )
    elements.append(
        Paragraph(
            "pour la Surveillance Énergétique Préservant la Confidentialité",
            heading2_style,
        )
    )
    elements.append(Spacer(1, 0.5 * inch))
    elements.append(
        Paragraph(f"<b>Dataset:</b> UK-DALE (Bâtiments 1, 2, 5)", body_style)
    )
    elements.append(
        Paragraph(f"<b>Date:</b> {datetime.now().strftime('%d %B %Y')}", body_style)
    )
    elements.append(
        Paragraph(
            "<b>Modèles:</b> Random Forest, XGBoost, LightGBM, Fed-GBM", body_style
        )
    )
    elements.append(PageBreak())

    # Table of Contents
    elements.append(Paragraph("Table des Matières", heading1_style))
    toc_data = [
        ["1.", "Introduction & Motivation"],
        ["2.", "Aperçu du Dataset UK-DALE"],
        ["3.", "Ingénierie des Caractéristiques"],
        ["4.", "Méthodologie & Pipeline"],
        ["5.", "Comparaison des Modèles d'Apprentissage Automatique"],
        ["6.", "Implémentation de l'Apprentissage Fédéré"],
        ["7.", "Résultats & Analyse"],
        ["8.", "Tableau de Bord Interactif (Streamlit)"],
        ["9.", "Conclusions & Perspectives"],
    ]
    toc_table = Table(toc_data, colWidths=[0.5 * inch, 5.5 * inch])
    toc_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(toc_table)
    elements.append(PageBreak())

    # Section 1: Introduction
    elements.append(Paragraph("1. Introduction & Motivation", heading1_style))
    elements.append(
        Paragraph(
            """
    La <b>Désagrégation d'Énergie Non Intrusive (NILM)</b> est une technologie permettant 
    d'identifier la consommation électrique individuelle des appareils ménagers en analysant 
    uniquement la consommation totale du foyer. Cette approche offre plusieurs avantages:
    """,
            body_style,
        )
    )

    intro_list = """
    • <b>Économies d'énergie:</b> Identification des appareils énergivores<br/>
    • <b>Confort utilisateur:</b> Pas de capteurs individuels nécessaires<br/>
    • <b>Smart Grid:</b> Gestion intelligente de la demande énergétique<br/>
    • <b>Maintenance prédictive:</b> Détection précoce d'anomalies<br/>
    • <b>Facturation détaillée:</b> Transparence de la consommation
    """
    elements.append(Paragraph(intro_list, body_style))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("<b>Défi Principal:</b>", heading2_style))
    elements.append(
        Paragraph(
            """
    Comment désagréger la consommation totale en contributions individuelles des appareils 
    tout en préservant la confidentialité des données des utilisateurs? Ce projet explore 
    cette problématique via l'apprentissage automatique et l'apprentissage fédéré.
    """,
            body_style,
        )
    )
    elements.append(PageBreak())

    # Section 2: Dataset
    elements.append(Paragraph("2. Aperçu du Dataset UK-DALE", heading1_style))
    elements.append(
        Paragraph(
            """
    Le dataset <b>UK-DALE (UK Domestic Appliance-Level Electricity)</b> est une base de 
    données open-source contenant des mesures détaillées de consommation électrique de 
    plusieurs foyers britanniques.
    """,
            body_style,
        )
    )

    elements.append(Paragraph("Caractéristiques du Dataset:", heading2_style))
    dataset_data = [
        ["Paramètre", "Valeur"],
        ["Bâtiments Utilisés", "Bâtiment 1, 2, 5"],
        ["Appareil Cible", "Réfrigérateur (ON/OFF)"],
        ["Échantillons Totaux", "60,477"],
        ["Bâtiment 1", "20,159 échantillons (17-24 Mars 2013)"],
        ["Bâtiment 2", "20,159 échantillons (20-27 Mai 2013)"],
        ["Bâtiment 5", "20,159 échantillons (29 Juin-6 Juillet 2014)"],
        ["Taille de Fenêtre", "60 secondes"],
        ["Format", "HDF5 avec NILMTK"],
    ]
    dataset_table = Table(dataset_data, colWidths=[2.5 * inch, 3.5 * inch])
    dataset_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3498db")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 12),
                ("FONTSIZE", (0, 1), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                ("GRID", (0, 0), (-1, -1), 1, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(dataset_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("<b>Note Importante:</b>", heading2_style))
    elements.append(
        Paragraph(
            """
    Les trois bâtiments ont été mesurés à des périodes différentes, créant une 
    <b>hétérogénéité temporelle</b> significative (variations saisonnières). Ce facteur 
    impacte fortement les performances de l'apprentissage fédéré.
    """,
            body_style,
        )
    )
    elements.append(PageBreak())

    # Section 3: Feature Engineering
    elements.append(Paragraph("3. Ingénierie des Caractéristiques", heading1_style))
    elements.append(
        Paragraph(
            """
    L'extraction de caractéristiques pertinentes est cruciale pour la performance des 
    modèles. Nous avons extrait <b>22 caractéristiques</b> réparties en trois catégories:
    """,
            body_style,
        )
    )

    elements.append(Paragraph("3.1 Caractéristiques Statistiques (13)", heading2_style))
    stats_features = """
    • Moyenne (mean) - Puissance moyenne sur la fenêtre<br/>
    • Écart-type (std) - Variabilité de la puissance<br/>
    • Maximum (max) - Pic de puissance<br/>
    • Minimum (min) - Puissance minimale<br/>
    • Médiane (median) - Valeur centrale<br/>
    • Variance (variance) - Dispersion des valeurs<br/>
    • Premier Quartile (Q1), Troisième Quartile (Q3)<br/>
    • Intervalle Interquartile (IQR)<br/>
    • Plage (range) - Différence max-min<br/>
    • Asymétrie (skewness) - Forme de distribution<br/>
    • Aplatissement (kurtosis) - Queue de distribution<br/>
    • Coefficient de Variation (CV)
    """
    elements.append(Paragraph(stats_features, body_style))

    elements.append(Paragraph("3.2 Caractéristiques Temporelles (6)", heading2_style))
    temporal_features = """
    • Heure du jour (hour) - Cycle de 24h<br/>
    • Jour de la semaine (day_of_week) - Lundi à Dimanche<br/>
    • Mois (month)<br/>
    • Jour du mois (day)<br/>
    • Minute (minute)<br/>
    • Seconde (second)
    """
    elements.append(Paragraph(temporal_features, body_style))

    elements.append(
        Paragraph("3.3 Caractéristiques Fréquentielles (3)", heading2_style)
    )
    freq_features = """
    • Composantes de densité spectrale de puissance (PSD)<br/>
    • Analyse fréquentielle pour identifier patterns périodiques<br/>
    • Signatures spectrales des appareils
    """
    elements.append(Paragraph(freq_features, body_style))
    elements.append(PageBreak())

    # Section 4: Methodology
    elements.append(Paragraph("4. Méthodologie & Pipeline", heading1_style))
    elements.append(
        Paragraph(
            """
    Le pipeline complet de traitement des données suit une approche structurée en 7 étapes:
    """,
            body_style,
        )
    )

    pipeline_data = [
        ["Étape", "Description", "Outils/Librairies"],
        ["1. Chargement", "Import données HDF5", "NILMTK, Pandas"],
        ["2. Prétraitement", "Fenêtrage 60s, nettoyage", "NumPy, Pandas"],
        ["3. Extraction", "22 caractéristiques", "SciPy, NumPy"],
        ["4. Division", "80% train / 20% test", "Scikit-learn"],
        ["5. Entraînement", "RF, XGBoost, LightGBM", "Sklearn, XGB, LGBM"],
        ["6. Évaluation", "Métriques & visualisations", "Matplotlib, Seaborn"],
        ["7. Déploiement", "Dashboard interactif", "Streamlit"],
    ]
    pipeline_table = Table(
        pipeline_data, colWidths=[0.8 * inch, 2.7 * inch, 2.5 * inch]
    )
    pipeline_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("BACKGROUND", (0, 1), (-1, -1), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    elements.append(pipeline_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("Division des Données:", heading2_style))
    split_info = """
    • <b>Entraînement:</b> 80% des données (48,381 échantillons)<br/>
    • <b>Test:</b> 20% des données (12,096 échantillons)<br/>
    • <b>Validation:</b> Validation croisée k-fold sur ensemble entraînement<br/>
    • <b>Stratification:</b> Distribution équilibrée ON/OFF maintenue
    """
    elements.append(Paragraph(split_info, body_style))
    elements.append(PageBreak())

    # Section 5: Model Comparison
    elements.append(Paragraph("5. Comparaison des Modèles ML", heading1_style))
    elements.append(
        Paragraph(
            """
    Trois algorithmes d'apprentissage automatique ont été comparés sur le Bâtiment 1 
    pour établir une baseline de performance:
    """,
            body_style,
        )
    )

    elements.append(Paragraph("5.1 Résultats Comparatifs", heading2_style))
    results_data = [
        ["Modèle", "Précision", "Precision", "Recall", "F1-Score"],
        ["Random Forest", "86.78%", "88%", "89%", "86.76%"],
        ["LightGBM", "87.11%", "87%", "87%", "87.13%"],
        ["XGBoost", "87.87%", "88%", "88%", "87.88%"],
    ]
    results_table = Table(
        results_data, colWidths=[1.5 * inch, 1 * inch, 1 * inch, 1 * inch, 1 * inch]
    )
    results_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#27ae60")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#d4edda")),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    elements.append(results_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("5.2 Analyse des Modèles", heading2_style))

    model_analysis = """
    <b>🥇 XGBoost (Meilleur Modèle):</b><br/>
    • Précision: 87.87% (la plus élevée)<br/>
    • Robuste aux valeurs aberrantes<br/>
    • Gestion efficace des données déséquilibrées<br/>
    • Temps d'entraînement modéré<br/><br/>
    
    <b>🥈 LightGBM:</b><br/>
    • Précision: 87.11% (très proche de XGBoost)<br/>
    • Entraînement plus rapide<br/>
    • Consommation mémoire optimisée<br/>
    • Bon compromis vitesse/performance<br/><br/>
    
    <b>🥉 Random Forest:</b><br/>
    • Précision: 86.78% (baseline solide)<br/>
    • Interprétabilité excellente<br/>
    • Moins sensible aux hyperparamètres<br/>
    • Plus lent à l'inférence
    """
    elements.append(Paragraph(model_analysis, body_style))
    elements.append(PageBreak())

    # Section 6: Federated Learning
    elements.append(Paragraph("6. Apprentissage Fédéré (Fed-GBM)", heading1_style))
    elements.append(
        Paragraph(
            """
    L'<b>Apprentissage Fédéré</b> permet l'entraînement collaboratif de modèles sur 
    plusieurs clients sans partager les données brutes, préservant ainsi la confidentialité.
    """,
            body_style,
        )
    )

    elements.append(Paragraph("6.1 Architecture Fed-GBM", heading2_style))
    arch_description = """
    <b>Composants:</b><br/>
    • <b>Serveur Central:</b> Agrège les prédictions des clients<br/>
    • <b>Client 1 (Bâtiment 1):</b> 20,159 échantillons, Mars 2013<br/>
    • <b>Client 2 (Bâtiment 2):</b> 20,159 échantillons, Mai 2013<br/>
    • <b>Client 3 (Bâtiment 5):</b> 20,159 échantillons, Juin-Juillet 2014<br/><br/>
    
    <b>Processus d'Entraînement:</b><br/>
    1. Chaque client entraîne un modèle XGBoost localement (80/20 split)<br/>
    2. Les modèles locaux génèrent des prédictions sur un ensemble test global<br/>
    3. Le serveur calcule la moyenne des probabilités de prédiction<br/>
    4. Prédiction finale: argmax(probabilités moyennées)<br/><br/>
    
    <b>Garantie de Confidentialité:</b><br/>
    • Les données brutes ne quittent jamais les appareils clients<br/>
    • Seules les prédictions sont partagées avec le serveur<br/>
    • Pas de reconstruction possible des données originales
    """
    elements.append(Paragraph(arch_description, body_style))
    elements.append(PageBreak())

    elements.append(Paragraph("6.2 Résultats Comparatifs", heading2_style))
    fed_results_data = [
        ["Approche", "Précision", "F1-Score", "Confidentialité", "Scalabilité"],
        ["Local (Avg)", "84.01%", "83.54%", "⚠️ Locale", "✅ Bonne"],
        ["Centralisé", "78.69%", "78.61%", "❌ Aucune", "⚠️ Goulot"],
        ["Fed-GBM", "63.32%", "63.09%", "✅ Totale", "✅ Excellente"],
    ]
    fed_table = Table(
        fed_results_data,
        colWidths=[1.3 * inch, 1 * inch, 1 * inch, 1.4 * inch, 1.3 * inch],
    )
    fed_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e74c3c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#d4edda")),
                ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#fff3cd")),
                ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#f8d7da")),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(fed_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("6.3 Performance par Bâtiment", heading2_style))
    building_results = [
        ["Bâtiment", "Local", "Fed-GBM", "Dégradation"],
        ["Bâtiment 1", "82.91%", "77.41%", "-5.5%"],
        ["Bâtiment 2", "80.48%", "43.25%", "-37.2% ⚠️"],
        ["Bâtiment 5", "88.64%", "69.30%", "-19.4%"],
    ]
    building_table = Table(
        building_results, colWidths=[1.5 * inch, 1.3 * inch, 1.3 * inch, 1.9 * inch]
    )
    building_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3498db")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#f8d7da")),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(building_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("6.4 Analyse du Compromis", heading2_style))
    tradeoff_analysis = """
    <b>Compromis Confidentialité vs Performance:</b><br/>
    • Fed-GBM offre <b>100% de confidentialité</b> (données jamais centralisées)<br/>
    • Coût: <b>-20.69% de précision</b> par rapport à la moyenne locale<br/>
    • Le Bâtiment 2 montre une <b>dégradation sévère (-37.2%)</b><br/><br/>
    
    <b>Causes de la Dégradation:</b><br/>
    • <b>Hétérogénéité temporelle:</b> Périodes différentes (variations saisonnières)<br/>
    • <b>Modèles d'appareils différents:</b> Même type mais puissance variable<br/>
    • <b>Patterns comportementaux:</b> Utilisation différente selon foyers<br/>
    • <b>Agrégation simple:</b> Moyenne ne gère pas bien les distributions hétérogènes
    """
    elements.append(Paragraph(tradeoff_analysis, body_style))
    elements.append(PageBreak())

    # Section 7: Results Analysis
    elements.append(Paragraph("7. Résultats & Analyse Détaillée", heading1_style))

    elements.append(Paragraph("7.1 Findings Clés", heading2_style))
    key_findings = """
    ✅ <b>Performance ML Centralisée:</b><br/>
    • XGBoost atteint 87.87% de précision sur le Bâtiment 1<br/>
    • Différence de seulement 1% entre les trois algorithmes<br/>
    • F1-Score équilibré indiquant bonne gestion des classes<br/><br/>
    
    ✅ <b>Apprentissage Fédéré:</b><br/>
    • Faisabilité démontrée pour la désagrégation énergétique<br/>
    • Préservation totale de la confidentialité des données<br/>
    • Scalabilité excellente (ajout de clients sans goulot)<br/><br/>
    
    ⚠️ <b>Défis Identifiés:</b><br/>
    • Hétérogénéité des données impacte fortement les performances<br/>
    • Bâtiment 2: dégradation sévère nécessite investigation<br/>
    • Agrégation simple insuffisante pour données hétérogènes<br/><br/>
    
    🎯 <b>Trade-off Quantifié:</b><br/>
    • -20.69% de précision pour 100% de confidentialité<br/>
    • Acceptable pour applications critiques en vie privée<br/>
    • Amélioration nécessaire pour déploiement production
    """
    elements.append(Paragraph(key_findings, body_style))

    elements.append(Paragraph("7.2 Recommandations d'Amélioration", heading2_style))
    recommendations = """
    <b>1. Agrégation Pondérée:</b><br/>
    • Pondérer par performance validation locale de chaque client<br/>
    • Donner plus de poids aux modèles performants<br/><br/>
    
    <b>2. Couches de Personnalisation:</b><br/>
    • Ajustement local après agrégation fédérée<br/>
    • Fine-tuning sur petite portion de données locales<br/><br/>
    
    <b>3. Fédération en Cluster:</b><br/>
    • Regrouper bâtiments similaires (même quartier, période)<br/>
    • Réduire l'hétérogénéité intra-cluster<br/><br/>
    
    <b>4. Confidentialité Différentielle:</b><br/>
    • Ajouter bruit gaussien aux prédictions partagées<br/>
    • Garanties formelles de confidentialité renforcées<br/><br/>
    
    <b>5. Transfer Learning:</b><br/>
    • Pré-entraînement sur données publiques<br/>
    • Adaptation aux spécificités locales
    """
    elements.append(Paragraph(recommendations, body_style))
    elements.append(PageBreak())

    # Section 8: Dashboard
    elements.append(Paragraph("8. Tableau de Bord Interactif", heading1_style))
    elements.append(
        Paragraph(
            """
    Un <b>tableau de bord Streamlit</b> complet a été développé pour visualiser et 
    interagir avec les résultats du projet. Entièrement en français, il offre 6 pages 
    interactives.
    """,
            body_style,
        )
    )

    elements.append(Paragraph("8.1 Pages du Dashboard", heading2_style))
    dashboard_pages = """
    <b>🏠 Accueil:</b><br/>
    • Métriques clés du projet (60,477 échantillons, 22 caractéristiques, 87.87% précision)<br/>
    • Vue d'ensemble de la méthodologie<br/>
    • Questions de recherche traitées (Q1-Q7)<br/>
    • Tableau récapitulatif complet des résultats<br/><br/>
    
    <b>📊 Exploration des Données:</b><br/>
    • Statistiques descriptives du dataset<br/>
    • Distribution des classes (ON/OFF)<br/>
    • Carte de corrélation entre caractéristiques<br/>
    • Analyse temporelle de l'utilisation horaire<br/><br/>
    
    <b>🔬 Analyse des Caractéristiques:</b><br/>
    • Distribution de la puissance moyenne et écart-type<br/>
    • Importance relative des 22 caractéristiques<br/>
    • Visualisation par catégorie (statistique, temporel, fréquentiel)<br/><br/>
    
    <b>🤖 Comparaison des Modèles:</b><br/>
    • Tableau comparatif RF vs LightGBM vs XGBoost<br/>
    • Graphique de précision et F1-Score<br/>
    • Graphique radar multi-métriques<br/>
    • Matrice de confusion du meilleur modèle<br/><br/>
    
    <b>🌐 Apprentissage Fédéré:</b><br/>
    • Architecture Fed-GBM avec diagramme<br/>
    • Comparaison Local vs Centralisé vs Fed-GBM<br/>
    • Performance par bâtiment avec dégradation<br/>
    • Visualisation compromis confidentialité-précision<br/>
    • Stratégies d'amélioration proposées<br/><br/>
    
    <b>📈 Prédiction en Direct:</b><br/>
    • Sliders interactifs pour caractéristiques d'entrée<br/>
    • Prédiction temps réel (ON/OFF avec confiance)<br/>
    • Jauge de probabilité visuelle<br/>
    • Impact des caractéristiques sur la prédiction<br/>
    • Simulateur de prédiction par lot (100 échantillons)
    """
    elements.append(Paragraph(dashboard_pages, body_style))

    elements.append(Paragraph("8.2 Technologies Utilisées", heading2_style))
    tech_stack = [
        ["Composant", "Technologies"],
        ["Frontend", "Streamlit 1.x"],
        ["Visualisation", "Matplotlib, Seaborn, Plotly"],
        ["Backend", "Python 3.12, NumPy, Pandas"],
        ["ML Models", "Scikit-learn, XGBoost, LightGBM"],
        ["Data I/O", "NILMTK, HDF5, Pickle"],
        ["Langue", "Français (100%)"],
    ]
    tech_table = Table(tech_stack, colWidths=[2 * inch, 4 * inch])
    tech_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#9b59b6")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(tech_table)
    elements.append(PageBreak())

    # Section 9: Conclusions
    elements.append(Paragraph("9. Conclusions & Perspectives", heading1_style))

    elements.append(Paragraph("9.1 Contributions du Projet", heading2_style))
    contributions = """
    <b>✅ Contributions Techniques:</b><br/>
    • Pipeline complet de désagrégation énergétique NILM<br/>
    • Extraction de 22 caractéristiques multi-dimensionnelles<br/>
    • Comparaison rigoureuse de 3 algorithmes d'apprentissage automatique<br/>
    • Implémentation fonctionnelle de Fed-GBM sur données réelles<br/>
    • Quantification du compromis confidentialité-performance<br/><br/>
    
    <b>✅ Contributions Méthodologiques:</b><br/>
    • Démonstration de faisabilité de l'apprentissage fédéré pour NILM<br/>
    • Identification impact critique de l'hétérogénéité temporelle<br/>
    • Établissement de baseline de performance (87.87% XGBoost)<br/>
    • Proposition de stratégies d'amélioration concrètes<br/><br/>
    
    <b>✅ Contributions Pratiques:</b><br/>
    • Dashboard interactif 100% français pour démonstration<br/>
    • Code reproductible et documenté<br/>
    • Visualisations claires et informatives<br/>
    • Documentation complète du projet
    """
    elements.append(Paragraph(contributions, body_style))

    elements.append(Paragraph("9.2 Perspectives Futures", heading2_style))
    perspectives = """
    <b>Court Terme (3-6 mois):</b><br/>
    • Implémenter agrégation pondérée avec validation croisée<br/>
    • Tester couches de personnalisation locale<br/>
    • Collecter données de bâtiments dans même période<br/>
    • Optimiser hyperparamètres Fed-GBM<br/><br/>
    
    <b>Moyen Terme (6-12 mois):</b><br/>
    • Étendre à plusieurs appareils (multi-classe)<br/>
    • Implémenter confidentialité différentielle<br/>
    • Déploiement sur dispositifs edge (Raspberry Pi)<br/>
    • Tests sur dataset UK-DALE complet (5 bâtiments)<br/><br/>
    
    <b>Long Terme (1-2 ans):</b><br/>
    • Collaboration avec fournisseurs d'énergie<br/>
    • Déploiement pilote sur compteurs intelligents réels<br/>
    • Publication scientifique des résultats<br/>
    • Open-source du framework Fed-NILM<br/><br/>
    
    <b>Applications Potentielles:</b><br/>
    • Smart Grids avec préservation de la vie privée<br/>
    • Facturation détaillée sans capteurs individuels<br/>
    • Maintenance prédictive des appareils<br/>
    • Optimisation de la demande énergétique<br/>
    • Détection de comportements anormaux
    """
    elements.append(Paragraph(perspectives, body_style))

    elements.append(Paragraph("9.3 Conclusion Générale", heading2_style))
    conclusion = """
    Ce projet démontre la <b>faisabilité technique</b> de l'apprentissage fédéré pour 
    la désagrégation énergétique non intrusive (NILM), tout en mettant en lumière les 
    <b>défis majeurs</b> liés à l'hétérogénéité des données distribuées.
    <br/><br/>
    
    Les résultats obtenus (87.87% en centralisé, 63.32% en fédéré) établissent un 
    <b>compromis quantifié</b> entre confidentialité et performance. Bien que la dégradation 
    de -20.69% soit significative, elle peut être acceptable dans des contextes où la 
    <b>protection de la vie privée</b> est primordiale.
    <br/><br/>
    
    Les stratégies d'amélioration proposées (agrégation pondérée, personnalisation, 
    clustering) offrent des <b>pistes concrètes</b> pour réduire cet écart et rendre 
    l'approche fédérée viable pour un déploiement à grande échelle dans les réseaux 
    intelligents de demain.
    <br/><br/>
    
    <b>L'avenir de la gestion énergétique intelligente passera nécessairement par des 
    approches préservant la confidentialité des utilisateurs. Ce projet pose les 
    premières pierres de cette transition.</b>
    """
    elements.append(Paragraph(conclusion, body_style))
    elements.append(PageBreak())

    # Summary page
    elements.append(Paragraph("Récapitulatif en Chiffres", heading1_style))
    elements.append(Spacer(1, 0.3 * inch))

    summary_data = [
        ["Métrique", "Valeur"],
        ["📊 Dataset", ""],
        ["  Bâtiments", "3 (UK-DALE 1, 2, 5)"],
        ["  Échantillons Totaux", "60,477"],
        ["  Période Couverte", "Mars 2013 - Juillet 2014"],
        ["  Appareil Cible", "Réfrigérateur"],
        ["", ""],
        ["🔬 Caractéristiques", ""],
        ["  Total Extractées", "22"],
        ["  Statistiques", "13"],
        ["  Temporelles", "6"],
        ["  Fréquentielles", "3"],
        ["", ""],
        ["🤖 Modèles ML", ""],
        ["  Random Forest", "86.78%"],
        ["  LightGBM", "87.11%"],
        ["  XGBoost (Best)", "87.87%"],
        ["", ""],
        ["🌐 Apprentissage Fédéré", ""],
        ["  Clients", "3"],
        ["  Local (Avg)", "84.01%"],
        ["  Centralisé", "78.69%"],
        ["  Fed-GBM", "63.32%"],
        ["  Compromis", "-20.69%"],
        ["", ""],
        ["💻 Dashboard", ""],
        ["  Pages", "6"],
        ["  Langue", "Français 100%"],
        ["  Framework", "Streamlit"],
    ]

    summary_table = Table(summary_data, colWidths=[3 * inch, 3 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#34495e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#ecf0f1")),
                ("BACKGROUND", (0, 7), (-1, 7), colors.HexColor("#ecf0f1")),
                ("BACKGROUND", (0, 12), (-1, 12), colors.HexColor("#ecf0f1")),
                ("BACKGROUND", (0, 18), (-1, 18), colors.HexColor("#ecf0f1")),
                ("BACKGROUND", (0, 25), (-1, 25), colors.HexColor("#ecf0f1")),
            ]
        )
    )
    elements.append(summary_table)

    # Build PDF
    doc.build(elements)
    print(f"✅ Présentation PDF générée: {filename}")
    return filename


if __name__ == "__main__":
    try:
        pdf_file = create_presentation_pdf()
        print(f"\n📄 Fichier créé: {pdf_file}")
        print("📍 Emplacement: Répertoire courant")
        print("\n✨ Utilisez ce PDF pour votre présentation!")
    except Exception as e:
        print(f"❌ Erreur lors de la génération: {e}")
        print("\nSi reportlab n'est pas installé, exécutez:")
        print("  pip install reportlab")
