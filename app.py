"""Streamlit workbench for the offline pedestrian experiment."""

import csv
import hashlib
import json

import cv2 as cv
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from calibration import Calibration, board_svg, calibrate, demo_photos
from clips import decode, demo_video, export_csv, measure, read_csv, score_clip, sheet
from scenes import OCC
from transfer import ROOT, metrics

st.set_page_config(page_title="Passage piéton · Laboratoire", page_icon="🚶", layout="wide")
st.markdown(
    """<style>
.block-container {max-width:1160px;padding-top:2.6rem}
h1 {letter-spacing:-.045em} h2,h3 {letter-spacing:-.025em}
[data-testid="stMetric"] {border-top:3px solid #08786d;padding:10px 0}
[data-testid="stMetricLabel"] {color:#35535b}
.kicker {font:600 .76rem monospace;letter-spacing:.13em;color:#007668}
</style><div class="kicker">VISION  /  LABORATOIRE DE MOBILITÉ</div>""",
    unsafe_allow_html=True,
)
st.title("Passage piéton")
st.caption("Franchissement d’une ligne dans la seconde à venir · Caméra fixe · Étude hors ligne")
page = st.radio(
    "Espace",
    ["Résultats", "Analyser un clip", "Calibrer la caméra", "Mes essais"],
    horizontal=True,
    label_visibility="collapsed",
)
st.divider()
state = st.session_state
state.setdefault("records", [])
state.setdefault("captures", [])
NAMES = {"simulation": "Simulation", "eth": "ETH · ligne à 6 m", "eth_shift": "ETH · ligne à 7 m"}


def chart(rows):
    # Each row shows two error rates on a common scale.
    img = Image.new("RGB", (960, 270), "#fbfaf6")
    draw = ImageDraw.Draw(img)
    scale = max(0.25, max(max(r["fp"] + r["fn"], r["baseline_errors"]) / r["n"] for r in rows))
    for i, row in enumerate(rows):
        y = 16 + 88 * i
        draw.text((0, y + 18), NAMES[row["dataset"]], fill="#172f3c", font_size=20)
        counts = [row["fp"] + row["fn"], row["baseline_errors"]]
        for j, (count, color) in enumerate(zip(counts, ["#007668", "#c56736"])):
            top = y + 30 * j
            draw.rounded_rectangle((202, top, 806, top + 19), 5, fill="#e1e9e6")
            w = round(604 * count / row["n"] / scale)
            if w:
                draw.rounded_rectangle((202, top, 202 + w, top + 19), 5, fill=color)
            draw.text(
                (824, top - 3), f"{100 * count / row['n']:.1f} %", font_size=19, fill="#172f3c"
            )
    return img


def results():
    summary = json.loads((ROOT / "results/transfer.json").read_text())
    if summary["weights"] != hashlib.sha256((ROOT / "models/linear.json").read_bytes()).hexdigest():
        st.warning("Les poids ont changé depuis le rapport. Relance make report.")
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.subheader("Du simulateur aux trajectoires annotées")
    hidden = right.radio(
        "Fin de l’historique masquée", OCC, format_func=lambda n: f"{n / 5:.1f} s", horizontal=True
    )
    rows = [r for r in summary["rows"] if r["hidden"] == hidden]
    base, eth, shift = rows
    a, b, c = st.columns(3)
    a.metric("Scènes simulées", base["n"])
    b.metric("Trajectoires ETH", eth["n"])
    c.metric("Franchissements manqués à 7 m", f"{shift['fn']} / {shift['positives']}")
    st.markdown("#### Part des erreurs de classification")
    st.markdown(
        ":green[**■ Modèle de position**]　 :orange[**■ Extrapolation à vitesse constante**]"
    )
    st.image(chart(rows), width="stretch")
    st.info(
        "À 6 m, le sens de marche suffit à séparer les deux classes. À 7 m, les mêmes personnes "
        "sont plus loin de la ligne que dans l’entraînement. Le modèle manque alors des passages "
        "que l’extrapolation simple prévoit correctement."
    )
    st.caption(
        "Le modèle reçoit les positions annotées. La détection et la calibration ne sont pas "
        "évaluées ici. Les deux lignes ETH sont virtuelles et utilisent les mêmes personnes."
    )
    with st.expander("Métriques et méthode"):
        st.table(
            pd.DataFrame(
                [
                    {
                        "Source": NAMES[r["dataset"]],
                        "Positifs": r["positives"],
                        "AUC": round(r["auc"], 4),
                        "Brier": round(r["brier"], 5),
                        "Faux positifs": r["fp"],
                        "Faux négatifs": r["fn"],
                    }
                    for r in rows
                ]
            )
        )
        st.write(
            "Huit positions à 5 Hz. Une seule fenêtre par personne. Les 2 000 premières "
            "annotations ETH couvrent 93 identifiants. Le seuil de décision reste à 0,5. "
            "Un score de Brier plus bas indique une erreur quadratique plus faible."
        )
        st.link_button("Consulter la source ETH", summary["source"])
    a, b = st.columns(2)
    a.download_button(
        "Télécharger le rapport",
        (ROOT / "results/transfer.md").read_bytes(),
        "rapport.md",
        "text/markdown",
    )
    b.download_button(
        "Télécharger les mesures", json.dumps(summary, indent=2), "mesures.json", "application/json"
    )


def camera():
    st.subheader("Calibrer une caméra fixe")
    st.write(
        "Imprime la mire en A4 paysage à 100 %. Mesure une case. Garde la même résolution, "
        "le même zoom et la même mise au point pour chaque prise et pour la vidéo."
    )
    st.download_button("Mire à imprimer · 10 × 7 cases", board_svg(), "mire.svg", "image/svg+xml")
    mode = st.radio("Source", ["Exemple simulé", "Photos", "Webcam"], horizontal=True)
    simulated = mode == "Exemple simulé"
    if simulated:
        st.caption(
            "12 projections d’une mire virtuelle. Ce profil ne peut pas corriger tes vidéos."
        )
        photos = demo_photos()
        size = 25.0
    else:
        size = st.number_input("Côté réel d’une case (mm)", 1.0, 200.0, 25.0)
        st.caption(
            "Prends au moins 8 photos. Vise 12 à 20 angles et positions variés, avec une "
            "marge blanche autour des 9 × 6 coins internes."
        )
        if mode == "Photos":
            files = st.file_uploader(
                "Vues de la mire", type=["png", "jpg", "jpeg"], accept_multiple_files=True
            )
            photos = [file.getvalue() for file in files]
        else:
            cam = st.camera_input("Photographier la mire", key=f"capture_{len(state.captures)}")
            if cam is not None and st.button("Conserver cette vue"):
                state.captures.append(cam.getvalue())
                st.rerun()
            if state.captures and st.button("Effacer les photos de cette session"):
                state.captures = []
                state.pop("profile", None)
                st.rerun()
            photos = state.captures
    if not photos:
        return
    st.caption(f"{len(photos)} vue(s) disponible(s)")
    st.image(photos[-4:], width=158)
    signature = (mode, size, tuple(hashlib.sha256(photo).digest() for photo in photos))
    if st.button("Calculer la calibration", type="primary"):
        with st.spinner("Recherche des coins et estimation des paramètres…"):
            profile, accepted = calibrate(photos, size, simulated)
        state.profile = (profile, accepted, photos[accepted[0]], signature)
    if "profile" in state and state.profile[3] == signature:
        profile, accepted, photo, _ = state.profile
        st.markdown("#### Dernier calcul")
        a, b, c = st.columns(3)
        a.metric("Vues retenues", len(accepted))
        b.metric("Reprojection RMS", f"{profile.rms:.3f} px")
        c.metric("Résolution", " × ".join(map(str, profile.size)))
        st.caption(
            "Erreur sur les images d’ajustement. Une faible erreur ne garantit pas "
            "la précision sur une nouvelle scène."
        )
        if profile.rms > 1:
            st.warning("Erreur supérieure à 1 px. Vérifie le flou, la planéité et les angles.")
        with st.expander("Vues, paramètres et aperçu de correction"):
            st.table(
                pd.DataFrame({"Vue": [i + 1 for i in accepted], "Erreur (px)": profile.errors})
            )
            image = cv.imdecode(np.frombuffer(photo, np.uint8), cv.IMREAD_COLOR)
            a, b = st.columns(2)
            a.image(image, channels="BGR", caption="Original")
            b.image(profile.correct(image), channels="BGR", caption="Correction optique")
            st.json(profile.dumps())
        if not profile.synthetic:
            st.download_button(
                "Enregistrer le profil", profile.dumps(), "camera.json", "application/json"
            )
            st.caption("Importe ce fichier dans Analyser un clip pour activer la correction.")


@st.cache_data(show_spinner=False)
def example():
    return demo_video()


def video():
    st.subheader("Observer huit images à 5 Hz")
    source = st.radio("Source", ["Clip simulé", "Mon fichier"], horizontal=True)
    demo = source == "Clip simulé"
    first, calibration = 0.2, None
    if demo:
        content = example()
        st.caption(
            "Exemple synthétique encodé en MJPEG. Les résultats restent hors du bilan personnel."
        )
    else:
        st.write(
            "Utilise un plan fixe, une personne volontaire de profil et un fond immobile. "
            "La première image doit être vide. Prévois 2,6 secondes de marche visible "
            "à partir du début choisi, à cadence constante."
        )
        upload = st.file_uploader("Vidéo locale", type=["mp4", "avi", "mov", "mkv", "webm"])
        config = st.file_uploader("Profil optique de cette caméra (facultatif)", type="json")
        if not upload:
            return
        calibration = Calibration.load(config.getvalue()) if config else None
        first = st.number_input("Début des observations (secondes)", 0.2, 60.0, 0.2, 0.2)
        content = upload.getvalue()
    fingerprint = (
        hashlib.sha256(content).hexdigest(),
        first,
        calibration.dumps() if calibration else "",
    )
    if state.get("fingerprint") != fingerprint:
        state.clip = decode(content, first, calibration)
        state.fingerprint = fingerprint
    clip = state.clip
    h, w = clip.empty.shape[:2]
    st.caption(
        f"{w} × {h} px · {clip.fps:.2f} images/s · "
        + ("Correction optique activée" if calibration else "Sans correction optique")
    )
    a, b, c = st.columns(3)
    line = a.slider("Ligne verticale (px)", 1, w - 1, round(w * 82 / 128))
    threshold = b.slider("Seuil de différence", 5, 160, 35)
    direction = c.selectbox("Sens du franchissement", ["Vers la droite", "Vers la gauche"])
    with st.expander("Vérifier le fond et le premier instant"):
        a, b = st.columns(2)
        a.image(clip.empty, caption="Référence vide")
        b.image(clip.past[0], caption="Première observation")
    boxes, gaps = measure(
        clip.empty, clip.past, line, threshold, 1 if direction == "Vers la droite" else -1
    )
    st.image(sheet(clip.past, line, boxes), width="stretch")
    st.caption(
        "Contrôle les huit silhouettes en turquoise. Le centre doit être du côté de départ "
        "à la dernière observation. La ligne jaune est une référence virtuelle."
    )
    if not 5 <= gaps[-1] <= 18:
        st.warning("Distance hors de la plage d’entraînement. Le score peut être mal calibré.")
    label = None
    ident = hashlib.sha256(repr((fingerprint, line, direction, threshold)).encode()).hexdigest()
    if not demo:
        st.markdown("#### Annoter les cinq images suivantes")
        st.image(sheet(clip.future, line), width="stretch")
        label = st.radio(
            "Le centre de la silhouette atteint-il la ligne dans le sens choisi ?",
            ["Oui", "Non", "Incertain"],
            index=None,
            horizontal=True,
            key=f"label_{ident}",
        )
        if label not in ("Oui", "Non"):
            st.caption(
                "Donne une réponse vérifiable avant de voir les scores. Écarte les cas incertains."
            )
            return
    rows = []
    for hidden, col in zip(OCC, st.columns(3)):
        p, cv_pred = score_clip(gaps, hidden)
        col.metric(f"Masque de {hidden / 5:.1f} s", f"{p:.1%}")
        col.caption("Vitesse constante · " + ("passage" if cv_pred else "aucun passage"))
        rows.append(
            dict(
                clip_sha256=clip.key,
                hidden=hidden,
                score=p,
                label=int(label == "Oui"),
                constant_velocity=int(cv_pred),
                start_s=first,
                line_px=line,
                threshold=threshold,
                direction=1 if direction == "Vers la droite" else -1,
                profile_sha256=hashlib.sha256(fingerprint[2].encode()).hexdigest()
                if calibration
                else "none",
            )
        )
    st.caption(
        "Scores du modèle de position, seuil de 50 %. Le masque retire les dernières positions "
        "après mesure de la séquence complète. Un score ne constitue pas un conseil de sécurité."
    )
    if demo:
        if st.checkbox("Révéler la seconde suivante"):
            st.image(sheet(clip.future, line), width="stretch")
    elif st.button("Enregistrer cet essai dans la session", type="primary"):
        state.records = [r for r in state.records if r["clip_sha256"] != clip.key] + rows
        st.success(
            "Essai enregistré dans Mes essais. Un nouveau calcul du même fichier le remplace."
        )


def records():
    st.subheader("Comparer mes vidéos à la simulation")
    st.caption(
        "Une vidéo indépendante par essai. Les résultats restent dans la session jusqu’à "
        "l’export. Le CSV ne contient aucune image."
    )
    file = st.file_uploader("Réimporter un bilan CSV (facultatif)", type="csv")
    if file and st.button("Fusionner avec la session"):
        rows = read_csv(file.getvalue().decode("utf-8-sig"))
        keys = {r["clip_sha256"] for r in rows}
        state.records = [r for r in state.records if r["clip_sha256"] not in keys] + rows
    if not state.records:
        st.info("Analyse ton premier fichier dans Analyser un clip pour créer un bilan.")
        return
    summary = json.loads((ROOT / "results/transfer.json").read_text())
    table = []
    for hidden in OCC:
        rows = [r for r in state.records if r["hidden"] == hidden]
        if not rows:
            continue
        m = metrics([r["label"] for r in rows], [r["score"] for r in rows])
        ref = next(
            r for r in summary["rows"] if r["hidden"] == hidden and r["dataset"] == "simulation"
        )
        table.append(
            {
                "Masque (s)": hidden / 5,
                "Clips": m["n"],
                "Positifs": m["positives"],
                "AUC vidéo": m["auc"],
                "AUC simulée": ref["auc"],
                "Écart AUC": None if m["auc"] is None else m["auc"] - ref["auc"],
                "Brier": m["brier"],
                "FP": m["fp"],
                "FN": m["fn"],
                "Erreurs vitesse constante": sum(
                    r["constant_velocity"] != r["label"] for r in rows
                ),
            }
        )
    st.table(pd.DataFrame(table))
    st.caption(
        "L’AUC exige les deux classes. L’écart inclut les erreurs de segmentation, "
        "les différences de scène et la sélection des clips. Les trois masques sont appariés."
    )
    st.download_button("Exporter le bilan CSV", export_csv(state.records), "essais.csv", "text/csv")
    if st.button("Effacer les mesures de la session"):
        state.records = []
        st.rerun()


try:
    {
        "Résultats": results,
        "Analyser un clip": video,
        "Calibrer la caméra": camera,
        "Mes essais": records,
    }[page]()
except (ValueError, cv.error, csv.Error) as exc:
    st.error(str(exc))
st.divider()
st.caption("Prototype de recherche · Traitement local · Aucune décision de sécurité")
