#!/usr/bin/env python3
"""
FlyWire Explorer — explorer le connectome complet du cerveau de la drosophile.

Données : connectome FlyWire, version publique 783
  - Dorkenwald et al. (2024) « Neuronal wiring diagram of an adult brain », Nature 634.
  - Schlegel et al. (2024) « Whole-brain annotation and multi-connectome cell typing
    of Drosophila », Nature 634  (types de cellules, classes, neurotransmetteurs).
  - Shiu et al. (2024) « A Drosophila computational brain model reveals sensorimotor
    processing », Nature 634  (table de connexions signées utilisée pour la simulation).

Commandes (voir LISEZMOI.md) :
  telecharger   télécharge les données publiques et prépare le cache
  info          chiffres clés du connectome
  chercher      cherche des neurones par type, nom ou identifiant
  neurone       fiche d'un neurone (ou d'un type) : entrées et sorties principales
  chemin        plus court chemin entre deux neurones ou deux types
  graphe        image du voisinage d'un neurone (PNG)
  carrefours    neurones par où passe le plus de « trafic » entre les sens et le corps
  simuler       simulation d'activité (intégration à fuite, inspirée de Shiu et al.)
  exporter-page prépare les données de la page web (dossier docs/)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# Sortie console en UTF-8 (accents) même sous Windows.
for _flux in (sys.stdout, sys.stderr):
    try:
        _flux.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# --------------------------------------------------------------------------------------
# Sources des données (épinglées sur un commit précis pour que les résultats restent
# reproductibles).
# --------------------------------------------------------------------------------------
SHIU_COMMIT = "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"
ANNOT_COMMIT = "a83b2776d60d5764cef36b927f5f9679c16c47a2"
SOURCES = {
    "Connectivity_783.parquet": (
        f"https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/{SHIU_COMMIT}/"
        "Connectivity_783.parquet"
    ),
    "neuron_annotations.tsv": (
        f"https://raw.githubusercontent.com/flyconnectome/flywire_annotations/{ANNOT_COMMIT}/"
        "supplemental_files/Supplemental_file1_neuron_annotations.tsv"
    ),
}

DOSSIER_DEFAUT = Path(__file__).resolve().parent / "donnees"
SEUIL_DEFAUT = 5  # convention FlyWire : >= 5 synapses pour une connexion fiable

COLONNES_ANNOT = [
    "root_id", "pos_x", "pos_y", "pos_z", "soma_x", "soma_y", "soma_z",
    "flow", "super_class", "cell_class", "cell_sub_class", "cell_type",
    "hemibrain_type", "top_nt", "top_nt_conf", "known_nt", "side", "nerve", "synonyms",
]
VERSION_CACHE = 3

# Abréviations des neurotransmetteurs pour l'affichage.
NT_COURT = {
    "acetylcholine": "ACh", "glutamate": "Glu", "gaba": "GABA", "dopamine": "DA",
    "serotonin": "5-HT", "octopamine": "OA", "histamine": "HA", "tyramine": "TA",
}


def nt_court(nt) -> str:
    return NT_COURT.get(str(nt), "?") if isinstance(nt, str) else "?"


def erreur(msg: str) -> None:
    print(f"Erreur : {msg}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------------------
# Téléchargement et préparation du cache
# --------------------------------------------------------------------------------------
def telecharger_fichier(url: str, cible: Path) -> None:
    tmp = cible.with_suffix(cible.suffix + ".part")
    print(f"  ↓ {cible.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "flywire-explorer"})
    with urllib.request.urlopen(req, timeout=120) as rep, open(tmp, "wb") as f:
        total = int(rep.headers.get("Content-Length") or 0)
        recu, t0 = 0, time.time()
        while True:
            bloc = rep.read(1 << 20)
            if not bloc:
                break
            f.write(bloc)
            recu += len(bloc)
            if total:
                pct = 100 * recu / total
                print(f"\r    {recu / 1e6:6.1f} / {total / 1e6:.1f} Mo ({pct:4.1f} %)", end="")
            else:
                print(f"\r    {recu / 1e6:6.1f} Mo", end="")
        print(f"  — {time.time() - t0:.0f} s")
    tmp.replace(cible)


RAPIDES = ("acetylcholine", "gaba", "glutamate", "histamine")
MODULATEURS = ("dopamine", "serotonin", "octopamine", "tyramine")


def nt_connu(texte) -> str | None:
    """Neurotransmetteur établi expérimentalement (colonne known_nt), s'il est sans ambiguïté.

    Un seul transmetteur rapide (ACh, GABA, glutamate, histamine) → celui-là ;
    seulement des neuromodulateurs → le premier d'entre eux ; sinon None.
    """
    if not isinstance(texte, str):
        return None
    rap, mod = [], []
    for t in texte.lower().replace(";", ",").split(","):
        t = t.strip()
        if t in RAPIDES and t not in rap:
            rap.append(t)
        elif t in MODULATEURS and t not in mod:
            mod.append(t)
    if len(rap) == 1:
        return rap[0]
    if not rap and mod:
        return mod[0]
    return None


def nt_corrige(ann: pd.DataFrame) -> pd.Series:
    """Transmetteur retenu : établi expérimentalement si connu, sinon prédit (top_nt)."""
    connu = ann.known_nt.map(nt_connu)
    return connu.where(connu.notna(), ann.top_nt.astype(object))


def signes_corriges(ann: pd.DataFrame) -> np.ndarray:
    """Signe de chaque neurone : +1 excitateur, -1 inhibiteur.

    Règle de Shiu et al. : ACh et neuromodulateurs = +1 ; GABA et glutamate = -1
    (on ajoute histamine = -1, inhibitrice chez la mouche). Le transmetteur vient des
    annotations FlyWire (établi expérimentalement d'abord, prédit sinon). Pourquoi ne pas
    garder la colonne de signes du fichier de Shiu (v783) ? Elle contredit la prédiction des
    annotations pour environ 4 % des neurones, dont une quarantaine d'interneurones du lobe
    antennaire prédits GABA/glutamate mais marqués excitateurs : ils s'excitent en boucle et
    la simulation s'emballe. Limite : le glutamate n'est pas toujours inhibiteur.
    """
    nt = nt_corrige(ann)
    return np.where(nt.isin(["gaba", "glutamate", "histamine"]), -1, 1).astype(np.int8)


def preparer(dossier: Path) -> None:
    """Convertit les fichiers bruts en un cache compact et rapide à charger."""
    print("Préparation du cache (une seule fois)…")
    ann = pd.read_csv(dossier / "neuron_annotations.tsv", sep="\t", usecols=COLONNES_ANNOT,
                      low_memory=False)
    con = pd.read_parquet(dossier / "Connectivity_783.parquet",
                          columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory"])

    # Tous les neurones : ceux annotés + ceux présents seulement dans les connexions.
    ids_con = pd.unique(np.concatenate([con.Presynaptic_ID.values, con.Postsynaptic_ID.values]))
    manquants = np.setdiff1d(ids_con, ann.root_id.values)
    if len(manquants):
        ann = pd.concat([ann, pd.DataFrame({"root_id": manquants})], ignore_index=True)
    ann = ann.drop_duplicates("root_id").reset_index(drop=True)
    for c in ["flow", "super_class", "cell_class", "cell_sub_class", "cell_type",
              "hemibrain_type", "top_nt", "known_nt", "side", "nerve", "synonyms"]:
        ann[c] = ann[c].astype("string")

    index = pd.Index(ann.root_id.values)
    aretes = pd.DataFrame({
        "pre": index.get_indexer(con.Presynaptic_ID.values).astype(np.int32),
        "post": index.get_indexer(con.Postsynaptic_ID.values).astype(np.int32),
        "syn": con.Connectivity.values.astype(np.int32),
        "signe": con.Excitatory.values.astype(np.int8),  # signe original de Shiu et al.
    })
    aretes["signe_corr"] = signes_corriges(ann)[aretes.pre.values]
    ann["nt"] = nt_corrige(ann).astype("string")
    assert (aretes.pre >= 0).all() and (aretes.post >= 0).all()
    ann.attrs = {}
    ann.to_parquet(dossier / "neurones.parquet", index=False)
    (dossier / "cache_version.txt").write_text(str(VERSION_CACHE))
    aretes.to_parquet(dossier / "connexions.parquet", index=False)
    print(f"  {fmt(len(ann))} neurones, {fmt(len(aretes))} connexions, "
          f"{fmt(aretes.syn.sum())} synapses")


def cmd_telecharger(args) -> None:
    dossier = Path(args.donnees)
    dossier.mkdir(parents=True, exist_ok=True)
    print(f"Dossier des données : {dossier}")
    for nom, url in SOURCES.items():
        cible = dossier / nom
        if cible.exists() and not args.forcer:
            print(f"  ✓ {nom} déjà présent")
            continue
        try:
            telecharger_fichier(url, cible)
        except Exception as e:  # réseau, proxy, etc.
            erreur(f"téléchargement de {nom} impossible ({e}).\n"
                   f"  Tu peux le télécharger à la main depuis :\n  {url}\n"
                   f"  et le placer dans {dossier} sous le nom {nom}.")
    preparer(dossier)
    print("Prêt ! Essaie :  python flywire_explorer.py info")


# --------------------------------------------------------------------------------------
# Chargement
# --------------------------------------------------------------------------------------
class Connectome:
    def __init__(self, dossier: Path):
        dossier = Path(dossier)
        fn, fc = dossier / "neurones.parquet", dossier / "connexions.parquet"
        fv = dossier / "cache_version.txt"
        a_jour = fv.exists() and fv.read_text().strip() == str(VERSION_CACHE)
        if not (fn.exists() and fc.exists() and a_jour):
            if (dossier / "Connectivity_783.parquet").exists() and (dossier / "neuron_annotations.tsv").exists():
                preparer(dossier)
            else:
                erreur(f"données introuvables dans {dossier}.\n"
                       "  Lance d'abord :  python flywire_explorer.py telecharger")
        self.n = pd.read_parquet(fn)
        self.a = pd.read_parquet(fc)
        self.N = len(self.n)
        self.index = pd.Index(self.n.root_id.values)
        # Étiquette lisible pour chaque neurone : type si connu, sinon classe.
        lab = self.n.cell_type.fillna(self.n.hemibrain_type)
        self.etiquette = lab.fillna("sans type").to_numpy(dtype=object)

    # ---- résolution d'un argument (id, type, nom) en liste d'indices ----------------
    def resoudre(self, texte: str, cote: str | None = None) -> tuple[np.ndarray, str]:
        t = str(texte).strip()
        ids = [x for x in t.replace(";", ",").split(",") if x.strip()]
        if ids and all(x.strip().isdigit() for x in ids):
            idx = self.index.get_indexer([int(x) for x in ids])
            if (idx < 0).any():
                inconnus = [ids[i] for i in np.where(idx < 0)[0]]
                erreur(f"identifiant(s) inconnu(s) dans la version 783 : {', '.join(inconnus)}")
            return idx, (t if len(ids) == 1 else f"{len(ids)} neurones")
        n = self.n
        masque = None
        for col in ["cell_type", "hemibrain_type"]:
            m = n[col].str.lower() == t.lower()
            if m.any():
                masque = m.fillna(False).to_numpy()
                break
        if masque is None:
            for col in ["cell_sub_class", "cell_class", "super_class"]:
                m = n[col].str.lower() == t.lower()
                if m.any():
                    masque = m.fillna(False).to_numpy()
                    break
        if masque is None:
            m = n.synonyms.str.lower().str.split(r"[;,]\s*", regex=True).apply(
                lambda l: isinstance(l, list) and t.lower() in [s.strip() for s in l])
            if m.any():
                masque = m.to_numpy()
        if masque is None:
            sugg = self.chercher(t, 8)
            msg = f"aucun neurone ne s'appelle exactement « {t} »."
            if len(sugg):
                msg += "\n  Suggestions : " + ", ".join(pd.unique(sugg.etiquette.astype(str))[:8])
            erreur(msg)
        if cote:
            masque = masque & (n.side.str.lower() == cote.lower()).fillna(False).to_numpy()
            if not masque.any():
                erreur(f"aucun « {t} » du côté {cote}.")
        return np.where(masque)[0], t

    def chercher(self, texte: str, limite: int = 30) -> pd.DataFrame:
        t = str(texte).lower()
        n = self.n
        champs = ["cell_type", "hemibrain_type", "synonyms", "cell_sub_class", "cell_class", "super_class"]
        m = np.zeros(self.N, dtype=bool)
        for c in champs:
            m |= n[c].str.lower().str.contains(t, regex=False).fillna(False).to_numpy()
        if t.isdigit():
            m |= n.root_id.astype(str).str.contains(t).to_numpy()
        res = n[m].copy()
        res["etiquette"] = self.etiquette[m]
        return res.head(limite) if limite else res

    def decrire(self, i: int) -> str:
        r = self.n.iloc[i]
        cote = r.side if isinstance(r.side, str) else "?"
        return f"{self.etiquette[i]} ({cote}, {nt_court(r.nt)}) #{r.root_id}"

    # ---- matrice creuse (pré -> post) ------------------------------------------------
    def matrice(self, seuil: int = 1, poids: str = "syn"):
        from scipy import sparse
        a = self.a if seuil <= 1 else self.a[self.a.syn >= seuil]
        if poids == "syn":
            v = a.syn.values.astype(np.float64)
        elif poids == "signe":
            v = (a.syn.values * a.signe.values).astype(np.float64)
        else:
            v = np.ones(len(a))
        return sparse.csr_matrix((v, (a.pre.values, a.post.values)), shape=(self.N, self.N))


def charger(args) -> Connectome:
    t0 = time.time()
    c = Connectome(Path(args.donnees))
    if getattr(args, "verbeux", False):
        print(f"(données chargées en {time.time() - t0:.1f} s)")
    return c


# --------------------------------------------------------------------------------------
# Commandes d'exploration
# --------------------------------------------------------------------------------------
def fmt(x) -> str:
    return f"{int(x):,}".replace(",", " ")


def cmd_info(args) -> None:
    c = charger(args)
    a = c.a
    print("Connectome FlyWire — cerveau complet de drosophile adulte (version 783)")
    print(f"  Neurones            : {fmt(c.N)}")
    print(f"  Paires connectées   : {fmt(len(a))}  (dont {fmt((a.syn >= 5).sum())} avec ≥ 5 synapses)")
    print(f"  Synapses            : {fmt(a.syn.sum())}")
    print("\nNeurones par grande classe :")
    for k, v in c.n.super_class.fillna("non annotée").value_counts().items():
        print(f"  {k:<20} {fmt(v):>8}")
    print("\nNeurotransmetteur retenu (établi si connu, sinon prédit) :")
    for k, v in c.n.nt.fillna("inconnu").value_counts().items():
        print(f"  {k:<20} {fmt(v):>8}")


def cmd_chercher(args) -> None:
    c = charger(args)
    res = c.chercher(args.texte, limite=0)
    if res.empty:
        print(f"Rien trouvé pour « {args.texte} ».")
        return
    print(f"{fmt(len(res))} neurone(s) trouvé(s) pour « {args.texte} ».")
    resume = (res.assign(cote=res.side.fillna("?"))
                 .groupby(["etiquette", "super_class"], dropna=False)
                 .agg(nombre=("root_id", "size"), exemple=("root_id", "first"))
                 .sort_values("nombre", ascending=False))
    print(f"\n{'type':<22}{'classe':<20}{'nombre':>7}  exemple d'identifiant")
    for (lab, sc), r in resume.head(args.limite).iterrows():
        print(f"{str(lab):<22}{str(sc):<20}{r.nombre:>7}  {r.exemple}")
    if len(resume) > args.limite:
        print(f"… et {len(resume) - args.limite} autres types (--limite pour en voir plus)")


def partenaires(c: Connectome, idx: np.ndarray, sens: str, seuil: int, par_type: bool) -> pd.DataFrame:
    a = c.a
    cle, autre = ("post", "pre") if sens == "entrees" else ("pre", "post")
    sel = a[np.isin(a[cle].values, idx)]
    sel = sel[sel.syn >= seuil]
    if sel.empty:
        return pd.DataFrame(columns=["partenaire", "neurones", "synapses", "nt", "pct"])
    total = sel.syn.sum()
    if par_type:
        grp = sel.assign(lab=c.etiquette[sel[autre].values]).groupby("lab")
        df = grp.agg(neurones=(autre, "nunique"), synapses=("syn", "sum")).reset_index()
        df = df.rename(columns={"lab": "partenaire"})
        # transmetteur du partenaire (le plus fréquent dans le type)
        nts = pd.Series(c.n.nt.values[sel[autre].values]).groupby(c.etiquette[sel[autre].values]).agg(
            lambda s: s.mode().iloc[0] if s.notna().any() else None)
        df["nt"] = df.partenaire.map(nts).map(nt_court)
    else:
        df = sel.groupby(autre).agg(synapses=("syn", "sum")).reset_index()
        df["partenaire"] = [c.decrire(i) for i in df[autre]]
        df["neurones"] = 1
        # transmetteur du partenaire
        df["nt"] = [nt_court(x) for x in c.n.nt.values[df[autre].values]]
    df["pct"] = 100 * df.synapses / total
    return df.sort_values("synapses", ascending=False)


def cmd_neurone(args) -> None:
    c = charger(args)
    idx, nom = c.resoudre(args.cible, args.cote)
    groupe = len(idx) > 1
    if groupe:
        sides = c.n.side.iloc[idx].fillna("?").value_counts().to_dict()
        quoi = nom if nom.endswith("neurones") else f"Type « {nom} » : {len(idx)} neurones"
        print(f"{quoi} {sides}")
    else:
        r = c.n.iloc[idx[0]]
        print(f"Neurone {r.root_id}")
        for lab, col in [("Type", "cell_type"), ("Type hemibrain", "hemibrain_type"),
                         ("Grande classe", "super_class"), ("Classe", "cell_class"),
                         ("Sous-classe", "cell_sub_class"), ("Côté", "side"), ("Nerf", "nerve"),
                         ("Flux", "flow")]:
            v = r[col]
            if isinstance(v, str):
                print(f"  {lab:<16}: {v}")
        if isinstance(r.known_nt, str):
            print(f"  {'Transm. établi':<16}: {r.known_nt}")
        if isinstance(r.top_nt, str):
            conf = f" (confiance {r.top_nt_conf:.2f})" if pd.notna(r.top_nt_conf) else ""
            print(f"  {'Transm. prédit':<16}: {r.top_nt}{conf}")
    par_type = groupe or args.par_type
    for sens, titre in [("entrees", "ENTRÉES (qui lui parle)"), ("sorties", "SORTIES (à qui il parle)")]:
        df = partenaires(c, idx, sens, args.seuil, par_type)
        tot = int(df.synapses.sum()) if len(df) else 0
        print(f"\n{titre} — {fmt(tot)} synapses, {len(df)} partenaires (seuil {args.seuil})")
        for _, r in df.head(args.top).iterrows():
            extra = f" [{r.neurones} neur.]" if par_type else ""
            print(f"  {int(r.synapses):>6} syn  {r.pct:5.1f} %  {r.nt:<5} {r.partenaire}{extra}")
        if sens == "sorties" and len(df):
            print("  (la colonne du milieu donne le transmetteur du partenaire)")


def cmd_chemin(args) -> None:
    from scipy.sparse.csgraph import dijkstra
    c = charger(args)
    src, nom_a = c.resoudre(args.depart)
    dst, nom_b = c.resoudre(args.arrivee)
    M = c.matrice(args.seuil, "syn")
    if args.fort:
        G = M.copy()
        G.data = 1.0 / G.data  # connexions fortes = « courtes »
        dist, pred, sources = dijkstra(G, directed=True, indices=src, return_predecessors=True,
                                       min_only=True)
    else:
        dist, pred, sources = dijkstra(M, directed=True, indices=src, unweighted=True,
                                       return_predecessors=True, min_only=True)
    d = dist[dst]
    if not np.isfinite(d).any():
        print(f"Aucun chemin de « {nom_a} » vers « {nom_b} » avec des connexions ≥ {args.seuil} synapses.")
        return
    cible = dst[np.argmin(d)]
    chemin = [cible]
    while pred[chemin[-1]] >= 0:
        chemin.append(pred[chemin[-1]])
    chemin = chemin[::-1]
    print(f"Plus court chemin {'(connexions les plus fortes) ' if args.fort else ''}"
          f"de « {nom_a} » vers « {nom_b} » : {len(chemin) - 1} étape(s)\n")
    for k, i in enumerate(chemin):
        print(f"  {k}. {c.decrire(i)}")
        if k < len(chemin) - 1:
            s = int(M[i, chemin[k + 1]])
            nt = nt_court(c.n.nt.iloc[i])
            signe = {"ACh": "excitateur", "GABA": "inhibiteur", "Glu": "inhibiteur",
                     "HA": "inhibiteur"}.get(nt, "modulateur")
            print(f"       │ {s} synapses ({signe})")
            print("       ▼")


def cmd_graphe(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = charger(args)
    idx, nom = c.resoudre(args.cible, args.cote)
    par_type = len(idx) > 1 or args.par_type
    ent = partenaires(c, idx, "entrees", args.seuil, par_type).head(args.top)
    sor = partenaires(c, idx, "sorties", args.seuil, par_type).head(args.top)
    couleurs = {"ACh": "#1f9d55", "Glu": "#d64545", "GABA": "#b02a7a", "DA": "#2b6cb0",
                "5-HT": "#d69e2e", "OA": "#805ad5", "?": "#888888"}
    fig, ax = plt.subplots(figsize=(12, max(5, 0.42 * max(len(ent), len(sor)) + 2)))
    ax.axis("off")
    centre = (0.5, 0.5)
    titre = nom if len(idx) > 1 else c.decrire(idx[0])
    ax.scatter([centre[0]], [centre[1]], s=900, color="#1240e0", zorder=3)
    ax.text(0.5, 0.57, titre, ha="center", va="bottom", fontsize=11, weight="bold", zorder=4,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1240e0"))
    smax = max([1] + list(ent.synapses) + list(sor.synapses))

    def colonne(df, x, gauche):
        n = len(df)
        for k, (_, r) in enumerate(df.iterrows()):
            y = 0.95 - 0.9 * (k + 0.5) / max(n, 1)
            col = couleurs.get(r.nt, "#888888")
            w = 0.6 + 6 * r.synapses / smax
            if gauche:
                ax.annotate("", xy=(0.465, 0.5), xytext=(x + 0.01, y),
                            arrowprops=dict(arrowstyle="-|>", lw=w, color=col, alpha=0.7))
            else:
                ax.annotate("", xy=(x - 0.01, y), xytext=(0.535, 0.5),
                            arrowprops=dict(arrowstyle="-|>", lw=w, color=col, alpha=0.7))
            lab = str(r.partenaire)
            if len(lab) > 46:
                lab = lab[:44] + "…"
            ax.text(x, y, f"{lab}  ({int(r.synapses)})" if gauche else f"({int(r.synapses)})  {lab}",
                    ha="right" if gauche else "left", va="center", fontsize=8.5)

    colonne(ent, 0.30, True)
    colonne(sor, 0.70, False)
    ax.text(0.05, 1.0, "Entrées", fontsize=12, weight="bold")
    ax.text(0.95, 1.0, "Sorties", fontsize=12, weight="bold", ha="right")
    leg = [plt.Line2D([0], [0], color=v, lw=3, label=k) for k, v in couleurs.items()]
    ax.legend(handles=leg, loc="lower center", ncol=7, frameon=False, fontsize=8,
              bbox_to_anchor=(0.5, -0.05))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.02, 1.03)
    import re
    sortie = args.sortie or f"voisinage_{re.sub(r'[^0-9A-Za-z.-]+', '_', str(nom))}.png"
    fig.savefig(sortie, dpi=150, bbox_inches="tight")
    print(f"Image enregistrée : {sortie}")


# --------------------------------------------------------------------------------------
# Simulation (intégration à fuite, d'après Shiu et al. 2024)
# --------------------------------------------------------------------------------------
PARAMS = dict(
    v_0=-52.0,      # mV, potentiel de repos
    v_rst=-52.0,    # mV, potentiel après une impulsion
    v_th=-45.0,     # mV, seuil
    t_mbr=20.0,     # ms, constante de temps de la membrane
    tau=5.0,        # ms, constante de temps synaptique
    t_rfc=2.2,      # ms, période réfractaire
    t_dly=1.8,      # ms, délai synaptique
    w_syn=0.275,    # mV par synapse
    f_poi=250,      # facteur des entrées de Poisson (assez pour déclencher une impulsion)
    dt=0.1,         # ms, pas de temps
)


def simuler(c: Connectome, stim: np.ndarray, freq: float = 150.0, duree: float = 1000.0,
            essais: int = 5, silencer: np.ndarray | None = None, stim2: np.ndarray | None = None,
            freq2: float = 0.0, graine: int = 0, raster: np.ndarray | None = None,
            params: dict | None = None, progres: bool = True, signes: str = "corriges"):
    """Simule le cerveau entier. Retourne (taux moyens en Hz par neurone, impulsions du raster).

    Même modèle que Shiu et al. : chaque neurone est une intégration à fuite ;
    une impulsion d'un neurone présynaptique ajoute (après 1,8 ms) w_syn × synapses × signe
    à la conductance du neurone postsynaptique. Les neurones stimulés reçoivent des entrées
    de Poisson à la fréquence demandée.
    """
    p = dict(PARAMS)
    if params:
        p.update(params)
    from scipy import sparse
    N, dt = c.N, p["dt"]
    sg = c.a.signe_corr.values if signes == "corriges" else c.a.signe.values
    W = sparse.csr_matrix(((c.a.syn.values * sg * p["w_syn"]).astype(np.float64),
                           (c.a.pre.values, c.a.post.values)), shape=(N, N))
    if silencer is not None and len(silencer):
        actif = np.ones(N)
        actif[silencer] = 0
        W = sparse.diags(actif) @ W  # coupe toutes les sorties des neurones silencés
        W = W.tocsr()
    indptr, indices, data = W.indptr, W.indices, W.data
    n_pas = int(round(duree / dt))
    D = int(round(p["t_dly"] / dt))
    n_rfc = int(round(p["t_rfc"] / dt))
    decay_g = np.exp(-dt / p["tau"])
    kick = p["w_syn"] * p["f_poi"]
    rng = np.random.default_rng(graine)
    compte = np.zeros(N, dtype=np.int64)
    rast_set = {} if raster is None else {int(i): k for k, i in enumerate(raster)}
    pointes = []  # (essai, k_raster, temps ms)
    groupes = [(np.asarray(stim, dtype=np.int64), freq)]
    if stim2 is not None and len(stim2) and freq2 > 0:
        groupes.append((np.asarray(stim2, dtype=np.int64), freq2))
    # comme dans le modèle d'origine, les neurones stimulés n'ont pas de période réfractaire
    n_rfc_arr = np.full(N, n_rfc, dtype=np.int32)
    for grp, _ in groupes:
        n_rfc_arr[grp] = 0
    t0 = time.time()
    for e in range(essais):
        v = np.full(N, p["v_0"])
        g = np.zeros(N)
        rfc = np.zeros(N, dtype=np.int32)
        tampon = np.zeros((D + 1, N))
        for t in range(n_pas):
            arrivee = tampon[t % (D + 1)]
            g += arrivee
            arrivee[:] = 0.0
            libre = rfc <= 0
            # intégration (Euler) hors période réfractaire
            v = np.where(libre, v + dt * (p["v_0"] - v + g) / p["t_mbr"], v)
            g = np.where(libre, g * decay_g, g)
            for grp, f in groupes:
                tir = grp[rng.random(len(grp)) < f * dt / 1000.0]
                v[tir] += kick
            spk = np.flatnonzero(libre & (v > p["v_th"]))
            rfc -= 1
            if spk.size:
                v[spk] = p["v_rst"]
                g[spk] = 0.0
                rfc[spk] = n_rfc_arr[spk]
                compte[spk] += 1
                deb, fin = indptr[spk], indptr[spk + 1]
                lens = fin - deb
                if lens.sum():
                    pos = np.repeat(deb - np.cumsum(lens) + lens, lens) + np.arange(lens.sum())
                    tampon[(t + D) % (D + 1)] += np.bincount(indices[pos], weights=data[pos], minlength=N)
                if rast_set:
                    for i in spk:
                        k = rast_set.get(int(i))
                        if k is not None:
                            pointes.append((e, k, round(t * dt, 1)))
        if progres:
            print(f"  essai {e + 1}/{essais} terminé ({time.time() - t0:.0f} s)")
    taux = compte / essais / (duree / 1000.0)
    return taux, pointes


def cmd_simuler(args) -> None:
    c = charger(args)
    stim = np.unique(np.concatenate([c.resoudre(s, args.cote)[0] for s in args.stimuler]))
    sil = (np.unique(np.concatenate([c.resoudre(s)[0] for s in args.silencer]))
           if args.silencer else None)
    stim2 = (np.unique(np.concatenate([c.resoudre(s, args.cote)[0] for s in args.stimuler2]))
             if args.stimuler2 else None)
    if args.frequence2 is None:
        args.frequence2 = args.frequence
    print(f"Simulation : {len(stim)} neurone(s) stimulé(s) à {args.frequence} Hz"
          + (f", {len(stim2)} autre(s) à {args.frequence2} Hz" if stim2 is not None else "")
          + (f", {len(sil)} silencé(s)" if sil is not None else "")
          + f", {args.duree:.0f} ms × {args.essais} essais")
    taux, _ = simuler(c, stim, args.frequence, args.duree, args.essais, sil, stim2, args.frequence2,
                      args.graine, signes=args.signes)
    stimules = set(stim.tolist()) | (set(stim2.tolist()) if stim2 is not None else set())
    actifs = np.flatnonzero(taux > 0)
    print(f"\n{len(actifs)} neurones ont émis au moins une impulsion "
          f"({len([i for i in actifs if i not in stimules])} en dehors des neurones stimulés).")
    ordre = [i for i in actifs[np.argsort(-taux[actifs])] if i not in stimules]
    print(f"\nNeurones les plus activés (hors stimulés) :")
    print(f"{'Hz':>7}  {'classe':<18} neurone")
    silences = set(sil.tolist()) if sil is not None else set()
    for i in ordre[:args.top]:
        marque = "  (silencé : il tire mais ses sorties sont coupées)" if i in silences else ""
        print(f"{taux[i]:7.1f}  {str(c.n.super_class.iloc[i]):<18} {c.decrire(i)}{marque}")
    if args.csv:
        df = pd.DataFrame({"root_id": c.n.root_id.values[actifs], "taux_hz": taux[actifs],
                           "type": c.etiquette[actifs], "classe": c.n.super_class.values[actifs],
                           "stimule": [i in stimules for i in actifs]})
        df.sort_values("taux_hz", ascending=False).to_csv(args.csv, index=False, encoding="utf-8-sig")
        print(f"\nRésultats complets : {args.csv}")


# --------------------------------------------------------------------------------------
# Export des données de la page web
# --------------------------------------------------------------------------------------
def cmd_exporter_page(args) -> None:
    import page_export  # module voisin
    page_export.exporter(charger(args), Path(args.sortie), simuler, partenaires, args)


# --------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="flywire_explorer",
                                 description="Explorer le connectome FlyWire (cerveau de drosophile).")
    ap.add_argument("--donnees", default=os.environ.get("FLYWIRE_DONNEES", str(DOSSIER_DEFAUT)),
                    help="dossier des données (défaut : ./donnees à côté du script)")
    ap.add_argument("--verbeux", action="store_true")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("telecharger", help="télécharge les données publiques (~130 Mo)")
    p.add_argument("--forcer", action="store_true", help="retélécharge même si présent")
    p.set_defaults(f=cmd_telecharger)

    sp.add_parser("info", help="chiffres clés").set_defaults(f=cmd_info)

    p = sp.add_parser("chercher", help="chercher des neurones par texte")
    p.add_argument("texte")
    p.add_argument("--limite", type=int, default=25)
    p.set_defaults(f=cmd_chercher)

    def commun(p, cible=True):
        if cible:
            p.add_argument("cible", help="identifiant, type (ex. DNp01) ou sous-classe (ex. sugar)")
            p.add_argument("--cote", choices=["left", "right", "center"], help="garder un seul côté")
            p.add_argument("--par-type", action="store_true", help="regrouper les partenaires par type")
            p.add_argument("--top", type=int, default=15)
        p.add_argument("--seuil", type=int, default=SEUIL_DEFAUT, help="synapses minimum (défaut 5)")

    p = sp.add_parser("neurone", help="fiche d'un neurone ou d'un type")
    commun(p)
    p.set_defaults(f=cmd_neurone)

    p = sp.add_parser("chemin", help="plus court chemin entre deux neurones/types")
    p.add_argument("depart")
    p.add_argument("arrivee")
    p.add_argument("--fort", action="store_true", help="préférer les connexions fortes plutôt que le moins d'étapes")
    commun(p, cible=False)
    p.set_defaults(f=cmd_chemin)

    p = sp.add_parser("graphe", help="image PNG du voisinage d'un neurone")
    commun(p)
    p.add_argument("--sortie", help="nom du fichier PNG")
    p.set_defaults(f=cmd_graphe)

    p = sp.add_parser("simuler", help="simulation d'activité du cerveau entier")
    p.add_argument("stimuler", nargs="+", help="neurones ou types à stimuler")
    p.add_argument("--cote", choices=["left", "right", "center"])
    p.add_argument("--frequence", type=float, default=150.0, help="Hz (défaut 150)")
    p.add_argument("--stimuler2", nargs="+", help="2e groupe stimulé à --frequence2")
    p.add_argument("--frequence2", type=float, help="Hz du 2e groupe (défaut : même que --frequence)")
    p.add_argument("--silencer", nargs="+", help="neurones ou types à faire taire")
    p.add_argument("--duree", type=float, default=1000.0, help="ms par essai (défaut 1000)")
    p.add_argument("--essais", type=int, default=5)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--csv", help="enregistrer tous les taux dans ce fichier CSV")
    p.add_argument("--signes", choices=["corriges", "shiu"], default="corriges",
                   help="corriges (défaut) : neurotransmetteurs établis d'abord ; "
                        "shiu : signes d'origine du fichier (peut s'emballer)")
    p.set_defaults(f=cmd_simuler)

    p = sp.add_parser("carrefours", help="carrefours entre les sens et les neurones de sortie")
    p.add_argument("--origines", type=int, default=300, help="origines tirées par sens (défaut 300)")
    p.add_argument("--seuil", type=int, default=SEUIL_DEFAUT)
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--sans-robustesse", action="store_true", help="ne pas tester les fermetures")
    p.set_defaults(f=lambda a: __import__("carrefours").cmd_carrefours(a, charger))

    p = sp.add_parser("exporter-page", help="prépare les données de la page web")
    p.add_argument("--sortie", default=str(Path(__file__).resolve().parent / "docs"))
    p.add_argument("--essais", type=int, default=5)
    p.set_defaults(f=cmd_exporter_page)

    args = ap.parse_args(argv)
    args.f(args)


if __name__ == "__main__":
    main()
