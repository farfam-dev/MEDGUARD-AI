import os
import streamlit as st
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

st.set_page_config(page_title="MEDGUARD AI", page_icon="🏥", layout="wide")

@st.cache_resource
def charger_modeles():
    chemin = os.path.join(os.path.dirname(__file__), "medguard_train.csv")
    df = pd.read_csv(chemin)
    X_train = df.drop(columns=["outcome_critical"])
    y_train = df["outcome_critical"]

    gb = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)
    rf = RandomForestClassifier(random_state=0).fit(X_train, y_train)
    is_fahrenheit = X_train["triage_temperature"].median() > 50
    return gb, rf, X_train.columns, is_fahrenheit

gb_model, rf_model, cols, is_fahrenheit = charger_modeles()

if "historique" not in st.session_state:
    st.session_state.historique = []

# En-tête
st.title("🏥 MEDGUARD AI — Prédiction d'Urgences & Triage Intelligent")
st.caption("Aide à la décision médicale (Gradient Boosting & Random Forest) • 🔒 Données anonymisées avant traitement IA (Loi 09-08 / RGPD)")
st.divider()

col_saisie, col_resultat = st.columns([1.3, 1], gap="large")

with col_saisie:
    st.subheader("📋 Dossier & Constantes du patient")
    id_c1, id_c2 = st.columns(2)
    with id_c1:
        patient_id = st.text_input("ID Patient (IPP)", value="PAT-001")
    with id_c2:
        patient_nom = st.text_input("Nom & Prénom (affichage écran uniquement)", value="Patient Test")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Identité & Constantes biomédicales**")
        age = st.number_input("Âge (ans)", 18, 110, 65)
        sexe = st.radio("Sexe", ["Homme", "Femme"], horizontal=True)
        temp_c = st.number_input("Température (°C)", 34.0, 42.5, 37.0, step=0.1)
        heartrate = st.number_input("Rythme cardiaque (bpm)", 30, 200, 80)
        resprate = st.number_input("Fréquence respiratoire (/min)", 8, 50, 16)
        o2sat = st.number_input("Oxygène SpO2 (%)", 60, 100, 98)
        sbp = st.number_input("Tension Systolique SBP (mmHg)", 50, 240, 125)
        dbp = st.number_input("Tension Diastolique DBP (mmHg)", 30, 150, 80)
        pain = st.slider("Douleur (0 à 10)", 0, 10, 2)
        esi_accueil = st.slider("Score ESI d'accueil (1=Vital, 5=Léger)", 1, 5, 3)

    with c2:
        st.markdown("**Symptômes principaux**")
        chest_pain = st.checkbox("Douleur thoracique")
        sob = st.checkbox("Essoufflement")
        fever = st.checkbox("Fièvre / Frissons")
        abd_pain = st.checkbox("Douleur abdominale")
        syncope = st.checkbox("Malaise / Syncope")

        st.markdown("**Antécédents & Historique médical**")
        diabete = st.checkbox("Diabète")
        hta = st.checkbox("Hypertension")
        arythmie = st.checkbox("Arythmie cardiaque")
        cardio_ant = st.checkbox("Infarctus / Insuffisance cardiaque")
        renal_cancer = st.checkbox("Maladie rénale / Cancer")
        n_ed_annee = st.number_input("Passages urgences (12 derniers mois)", 0, 20, 0)
        n_hosp_annee = st.number_input("Hospitalisations (12 derniers mois)", 0, 20, 0)
        n_icu_annee = st.number_input("Passages en réanimation (12 derniers mois)", 0, 10, 0)

    analyser = st.button("🔍 Analyser le patient", type="primary", use_container_width=True)

with col_resultat:
    st.subheader("🩺 Résultat MEDGUARD AI")
    if analyser:
        # L'IA ne reçoit AUCUN nom ni ID (anonymisation)
        patient = pd.Series(0.0, index=cols)

        if "age" in patient.index: patient["age"] = age
        if "gender" in patient.index: patient["gender"] = 1 if sexe == "Homme" else 0
        if "triage_temperature" in patient.index:
            patient["triage_temperature"] = (temp_c * 9 / 5 + 32) if is_fahrenheit else temp_c
        if "triage_heartrate" in patient.index: patient["triage_heartrate"] = heartrate
        if "triage_resprate" in patient.index: patient["triage_resprate"] = resprate
        if "triage_o2sat" in patient.index: patient["triage_o2sat"] = o2sat
        if "triage_sbp" in patient.index: patient["triage_sbp"] = sbp
        if "triage_dbp" in patient.index: patient["triage_dbp"] = dbp
        if "triage_pain" in patient.index: patient["triage_pain"] = pain
        if "triage_acuity" in patient.index: patient["triage_acuity"] = esi_accueil
        if "n_ed_365d" in patient.index: patient["n_ed_365d"] = n_ed_annee
        if "n_hosp_365d" in patient.index: patient["n_hosp_365d"] = n_hosp_annee
        if "n_icu_365d" in patient.index: patient["n_icu_365d"] = n_icu_annee

        if chest_pain and "chiefcom_chest_pain" in patient.index: patient["chiefcom_chest_pain"] = 1
        if sob and "chiefcom_shortness_of_breath" in patient.index: patient["chiefcom_shortness_of_breath"] = 1
        if fever and "chiefcom_fever_chills" in patient.index: patient["chiefcom_fever_chills"] = 1
        if abd_pain and "chiefcom_abdominal_pain" in patient.index: patient["chiefcom_abdominal_pain"] = 1
        if syncope and "chiefcom_syncope" in patient.index: patient["chiefcom_syncope"] = 1

        if diabete and "cci_DM1" in patient.index: patient["cci_DM1"] = 1
        if hta and "eci_HTN1" in patient.index: patient["eci_HTN1"] = 1
        if arythmie and "eci_Arrhythmia" in patient.index: patient["eci_Arrhythmia"] = 1
        if cardio_ant:
            if "cci_MI" in patient.index: patient["cci_MI"] = 1
            if "cci_CHF" in patient.index: patient["cci_CHF"] = 1
        if renal_cancer:
            if "cci_Renal" in patient.index: patient["cci_Renal"] = 1
            if "cci_Cancer1" in patient.index: patient["cci_Cancer1"] = 1

        X_patient = pd.DataFrame([patient], columns=cols)
        prob_gb = float(gb_model.predict_proba(X_patient)[0][1]) * 100
        prob_rf = float(rf_model.predict_proba(X_patient)[0][1]) * 100
        score_final = (prob_gb + prob_rf) / 2

        constantes_normales = (
            36.0 <= temp_c <= 38.0 and 55 <= heartrate <= 100
            and 12 <= resprate <= 20 and o2sat >= 95 and 100 <= sbp <= 145
        )
        drapeau_rouge = (
            (chest_pain and (cardio_ant or diabete or age >= 60))
            or (syncope and age >= 65)
            or (pain >= 8 and age >= 65)
        )

        st.markdown(f"**📁 Dossier :** `{patient_id}` — **{patient_nom}** ({age} ans)")

        if score_final >= 50 or o2sat < 90 or sbp < 85 or esi_accueil == 1:
            triage_label = "🔴 ROUGE — CRITIQUE"
            priorite = 1
            st.error("🔴 ROUGE — URGENCE CRITIQUE\n\nPrise en charge immédiate requise (Risque élevé de réanimation).")
        elif score_final >= 20 or o2sat < 94 or heartrate > 110 or temp_c >= 39.0 or esi_accueil == 2 or drapeau_rouge:
            triage_label = "🟠 ORANGE — URGENT"
            priorite = 2
            st.warning("🟠 ORANGE — URGENT\n\nSurveillance rapprochée et bilan médical / ECG rapide requis.")
        else:
            triage_label = "🟢 VERT — STABLE"
            priorite = 3
            st.success("🟢 VERT — PATIENT STABLE\n\nAttente standard aux urgences.")

        m1, m2, m3 = st.columns(3)
        m1.metric("Risque Global", f"{score_final:.1f} %")
        m2.metric("Gradient Boosting", f"{prob_gb:.1f} %")
        m3.metric("Random Forest", f"{prob_rf:.1f} %")

        st.progress(min(int(score_final), 100))

        st.markdown("**🩺 Facteurs & Alertes détectés :**")
        alertes = []
        if o2sat < 92: alertes.append(f"⚠️ Hypoxémie (SpO2 basse : {o2sat}%)")
        if sbp < 90: alertes.append(f"⚠️ Hypotension sévère (SBP : {sbp} mmHg)")
        if sbp > 180: alertes.append(f"⚠️ Poussée hypertensive (SBP : {sbp} mmHg)")
        if heartrate > 110: alertes.append(f"⚠️ Tachycardie (Pouls : {heartrate} bpm)")
        if heartrate < 50: alertes.append(f"⚠️ Bradycardie (Pouls : {heartrate} bpm)")
        if temp_c >= 38.5: alertes.append(f"⚠️ Fièvre élevée ({temp_c} °C)")
        if temp_c <= 35.5: alertes.append(f"⚠️ Hypothermie ({temp_c} °C)")
        if resprate > 24: alertes.append(f"⚠️ Tachypnée (Resp. : {resprate}/min)")
        if constantes_normales and (score_final >= 20 or drapeau_rouge):
            alertes.append("🔎 ALERTE SILENCIEUSE : Constantes normales, mais symptômes/terrain à haut risque !")
        if chest_pain: alertes.append("⚠️ Douleur thoracique signalée")
        if syncope: alertes.append("⚠️ Malaise / Syncope")
        if n_icu_annee >= 1 or n_hosp_annee >= 2: alertes.append("⚠️ Antécédent d'hospitalisations/réanimation récentes")
        if cardio_ant or arythmie: alertes.append("⚠️ Antécédent cardiovasculaire majeur")

        if alertes:
            for a in alertes:
                st.write(a)
        else:
            st.write("✅ Constantes vitales et terrain dans les normes.")

        st.info("ℹ️ Outil d'aide à la décision médicale : la validation finale appartient toujours au médecin.")

        # Ajouter à la file d'attente triée
        st.session_state.historique.append({
            "Priorité": priorite,
            "ID Patient": patient_id,
            "Nom": patient_nom,
            "Âge": age,
            "Triage": triage_label,
            "Risque (%)": round(score_final, 1),
            "SpO2 (%)": o2sat,
            "Tension (mmHg)": f"{sbp}/{dbp}",
            "Pouls (bpm)": heartrate,
        })
    else:
        st.info("👈 Remplis l'ID, le Nom et les constantes du patient à gauche puis clique sur **« Analyser le patient »**.")

# File d'attente des urgences en bas
st.divider()
col_titre, col_btn = st.columns([4, 1])
with col_titre:
    st.subheader("📋 File d'attente des urgences (Triée automatiquement par gravité)")
with col_btn:
    if st.button("🗑️ Vider la liste"):
        st.session_state.historique = []

if st.session_state.historique:
    df_file = pd.DataFrame(st.session_state.historique)
    df_file = df_file.sort_values(by=["Priorité", "Risque (%)"], ascending=[True, False]).drop(columns=["Priorité"])
    st.dataframe(df_file, use_container_width=True, hide_index=True)
else:
    st.caption("Aucun patient analysé pour le moment. Teste 2 ou 3 patients (ex: PAT-001, PAT-002, PAT-003) pour voir le tri automatique en direct !")